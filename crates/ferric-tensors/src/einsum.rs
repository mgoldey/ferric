//! Runtime engine for a binary tensor contraction.
//!
//! [`einsum_binary_batched`] is what the `einsum!` macro lowers to;
//! [`einsum_binary`] is the no-batch, unit-scale special case. Given two
//! operands and the positions of their batch / free / contracted axes, the
//! engine permutes each operand so those axis groups are contiguous, reshapes,
//! calls the k-blocked GEMM engine (one call, or one per batch slice when
//! there are batch axes — each slice rounds exactly as the unbatched call
//! would; slices with no free extent are a vectorized batched dot instead),
//! applies the scale factor, and reshapes the result to the
//! requested output shape. Any required permutation copy is logged at debug
//! level so hot transposes are discoverable.

use ferric_core::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ferric_einsum_spec::Spec;
use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayD, ArrayView3, ArrayViewD, ArrayViewMutD, IxDyn};
use thiserror::Error;

/// Errors from a contraction.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TensorError {
    /// A contracted axis had different lengths in the two operands.
    #[error("contracted-dimension mismatch: left {left} vs right {right}")]
    ContractedDimMismatch {
        /// Product of the left operand's contracted-axis extents.
        left: usize,
        /// Product of the right operand's contracted-axis extents.
        right: usize,
    },
    /// The computed 2D product shape could not be reshaped to the output shape.
    #[error("output reshape failed: product has {got} elements, output shape needs {want}")]
    OutputReshape {
        /// Element count of the computed product (batch size, if any, times
        /// left-free size times right-free size).
        got: usize,
        /// Element count of the requested output shape (at least 1).
        want: usize,
    },
    /// A run-time spec ([`einsum_dyn`]) failed to parse.
    #[error("invalid einsum spec: {0}")]
    Spec(String),
    /// A run-time operand's rank or an index's extents disagree with the spec.
    #[error("einsum operand mismatch: {0}")]
    Operand(String),
    /// A stored operand or output could not be read, recomputed or written.
    #[error(transparent)]
    Store(#[from] ferric_core::error::FerricError),
}

impl From<TensorError> for ferric_core::error::FerricError {
    fn from(e: TensorError) -> Self {
        match e {
            TensorError::Store(e) => e,
            e => Self::General(e.to_string()),
        }
    }
}

/// Contract two operands over their contracted axes into one GEMM.
///
/// - `*_free`: axis positions (into the operand) that survive into the output.
/// - `*_contr`: axis positions that are summed over. Must be the same logical
///   axes in both operands (the macro guarantees ordering matches).
/// - `out_shape`: the shape of the result (free_left dims then free_right dims).
///   Empty slice means a scalar (returned as a length-1 `ArrayD` of shape `[]`).
///
/// This is the plain (no batch axes, unit scale) entry point. See
/// [`einsum_binary_batched`] for diagonal/batch axes and a scale factor.
///
/// Each operand is handed to the GEMM as a strided view whenever its axis
/// groups can be merged into one stride each (see `operand3`): the identity
/// order, the exact group swap, and any other order whose groups happen to be
/// contiguous in memory read the caller's data in place, with the transpose
/// absorbed into dgemm's `transa`/`transb` flag. Only genuinely interleaved
/// orders are gathered into a contiguous copy.
pub fn einsum_binary(
    left: ArrayViewD<f64>,
    left_free: &[usize],
    left_contr: &[usize],
    right: ArrayViewD<f64>,
    right_free: &[usize],
    right_contr: &[usize],
    out_shape: &[usize],
) -> Result<ArrayD<f64>, TensorError> {
    // Threading model, in two independent layers (see `contract_core` for the
    // dispatch and `gemm_row_banded` for the details):
    //
    // 1. `gemm_row_banded` fans the GEMM out over rayon on disjoint bands
    //    of output ROWS, with OpenBLAS pinned to 1 inside. This is
    //    bit-identical to the serial product BY CONSTRUCTION (disjoint
    //    writes, unchanged per-element k-order) and thread-count
    //    independent, so it is ON by default. Below its size threshold, or
    //    inside an enclosing rayon region, it degrades to the serial
    //    `gemm_kblocked` with the caller's opt-in BLAS count.
    //
    // 2. The OpenBLAS opt-in (`FERRIC_BLAS_THREADS`) is unchanged and still
    //    applies on that serial path. It parallelizes over m/n INSIDE a
    //    block, so it does NOT preserve bit-identity (CCSD across
    //    FERRIC_BLAS_THREADS 1..12 shows 4 bit patterns, 5 ulp). That is why
    //    it stays opt-in while (1) does not need to be.
    let mut out = ArrayD::<f64>::zeros(IxDyn(out_shape));
    let l = Side {
        op: left,
        batch: &[],
        free: left_free,
        contr: left_contr,
    };
    let r = Side {
        op: right,
        batch: &[],
        free: right_free,
        contr: right_contr,
    };
    contract_core(
        l,
        r,
        out.as_slice_mut().expect("fresh array is contiguous"),
        1.0,
        0.0,
    )?;
    Ok(out)
}

/// Contract two operands under a spec string chosen at RUN time.
///
/// Same spec rules and the same engine as the `einsum!` macro (both parse with
/// `ferric_einsum_spec`), but every check the macro does at compile time is
/// a [`TensorError`] here: a malformed spec, an operand whose rank differs
/// from its term, or a shared index whose extents differ between operands.
/// A scalar spec (`"ij,ij->"`) returns a 0-dimensional array.
pub fn einsum_dyn(
    spec: &str,
    left: ArrayViewD<f64>,
    right: ArrayViewD<f64>,
    scale: f64,
) -> Result<ArrayD<f64>, TensorError> {
    let s = ferric_einsum_spec::parse(spec).map_err(TensorError::Spec)?;
    let out_shape = checked_out_shape(spec, &s, &left, &right)?;
    // Zero-extent axes are handled inside `einsum_binary_batched` (shared
    // with the macro path).
    einsum_binary_batched(
        left,
        &s.left_batch,
        &s.left_free,
        &s.left_contr,
        right,
        &s.right_batch,
        &s.right_free,
        &s.right_contr,
        &out_shape,
        scale,
    )
}

/// Validate ranks and shared extents of `left`/`right` against `s`, and return
/// the output shape (batch, left-free, right-free extents).
fn checked_out_shape(
    spec: &str,
    s: &Spec,
    left: &ArrayViewD<f64>,
    right: &ArrayViewD<f64>,
) -> Result<Vec<usize>, TensorError> {
    let ranks = [
        ("left", left.ndim(), s.left_rank),
        ("right", right.ndim(), s.right_rank),
    ];
    for (which, ndim, rank) in ranks {
        if ndim != rank {
            return Err(TensorError::Operand(format!(
                "{which} operand has {ndim} axes, spec '{spec}' gives it {rank}"
            )));
        }
    }
    let shared = s.left_batch.iter().zip(&s.right_batch);
    for (&lp, &rp) in shared.chain(s.left_contr.iter().zip(&s.right_contr)) {
        let (ln, rn) = (left.shape()[lp], right.shape()[rp]);
        if ln != rn {
            return Err(TensorError::Operand(format!(
                "shared index at left axis {lp} has extent {ln} but right axis {rp} has {rn}"
            )));
        }
    }
    Ok(s.out_from_batch
        .iter()
        .map(|&p| left.shape()[p])
        .chain(s.out_from_left.iter().map(|&p| left.shape()[p]))
        .chain(s.out_from_right.iter().map(|&p| right.shape()[p]))
        .collect())
}

/// Contract two operands under a run-time spec into a caller-owned buffer:
/// `out = alpha * (left . right) + beta * out`, the BLAS `C = alpha*A*B +
/// beta*C` convention.
///
/// `out` must have exactly the result's shape and be C-contiguous (the
/// `einsum_dyn` result layout), else [`TensorError::Operand`]. With
/// `beta == 0` the buffer's old contents are never read (it may hold NaN or
/// uninitialised-looking data); with `beta == 1` the product accumulates. No
/// result array is allocated: the GEMM writes into `out`, and `alpha` is
/// folded into it rather than applied in a second pass over the result.
///
/// Rounding: `alpha` is applied inside the GEMM here, whereas [`einsum_dyn`]'s
/// `scale` multiplies the finished product, so `alpha != 1` can differ from
/// `einsum_dyn(.., scale = alpha)` in the last bits (never for `alpha == 1`).
///
/// A zero-extent operand is an empty sum: `out = beta * out`.
pub fn einsum_dyn_into(
    spec: &str,
    left: ArrayViewD<f64>,
    right: ArrayViewD<f64>,
    out: ArrayViewMutD<f64>,
    alpha: f64,
    beta: f64,
) -> Result<(), TensorError> {
    let s = ferric_einsum_spec::parse(spec).map_err(TensorError::Spec)?;
    let out_shape = checked_out_shape(spec, &s, &left, &right)?;
    einsum_spec_into(&s, left, right, out, alpha, beta, &out_shape)
}

/// [`einsum_dyn_into`] for an already-parsed, already-validated spec.
/// `out_shape` is the result shape ([`checked_out_shape`]).
pub(crate) fn einsum_spec_into(
    s: &Spec,
    left: ArrayViewD<f64>,
    right: ArrayViewD<f64>,
    mut out: ArrayViewMutD<f64>,
    alpha: f64,
    beta: f64,
    out_shape: &[usize],
) -> Result<(), TensorError> {
    if out.shape() != out_shape {
        return Err(TensorError::Operand(format!(
            "out has shape {:?}, the result has shape {:?}",
            out.shape(),
            out_shape
        )));
    }
    let Some(buf) = out.as_slice_mut() else {
        return Err(TensorError::Operand(
            "out must be a C-contiguous array".to_string(),
        ));
    };
    let l = Side {
        op: left,
        batch: &s.left_batch,
        free: &s.left_free,
        contr: &s.left_contr,
    };
    let r = Side {
        op: right,
        batch: &s.right_batch,
        free: &s.right_free,
        contr: &s.right_contr,
    };
    contract_core(l, r, buf, alpha, beta)
}

/// Contract two operands with optional *batch* (diagonal) axes and a scale.
///
/// Batch axes are indices that appear in BOTH inputs and the OUTPUT — they are
/// iterated element-wise rather than contracted or outer-product'd. For each
/// fixed batch index the remaining free/contracted axes form an independent
/// contraction (`ij,ij->ij` Hadamard, `kij,kij->ij` per-element dot over `k`).
/// The whole result is multiplied by `scale`.
///
/// - `*_batch`: batch axis positions in each operand, in the SAME logical order
///   (the macro guarantees the orders match). `out_batch` gives their positions
///   in the output; batch dims always lead the output (`batch..., left_free...,
///   right_free...`), which the macro enforces.
/// - When `*_batch` is empty this is exactly [`einsum_binary`] times `scale`.
///
/// `scale` multiplies the finished product (a pass over the result), so every
/// batch slice rounds exactly as the unbatched call would;
/// `batched_is_bit_identical_to_loop_of_unbatched` pins this. Use
/// [`einsum_dyn_into`] to fold the factor into the GEMM instead.
#[allow(clippy::too_many_arguments)]
pub fn einsum_binary_batched(
    left: ArrayViewD<f64>,
    left_batch: &[usize],
    left_free: &[usize],
    left_contr: &[usize],
    right: ArrayViewD<f64>,
    right_batch: &[usize],
    right_free: &[usize],
    right_contr: &[usize],
    out_shape: &[usize],
    scale: f64,
) -> Result<ArrayD<f64>, TensorError> {
    let mut out = ArrayD::<f64>::zeros(IxDyn(out_shape));
    let l = Side {
        op: left,
        batch: left_batch,
        free: left_free,
        contr: left_contr,
    };
    let r = Side {
        op: right,
        batch: right_batch,
        free: right_free,
        contr: right_contr,
    };
    // The shapes are checked in `contract_core`; a zero-extent axis leaves the
    // zeros above (the sum over nothing) and `scale` of zero is zero.
    contract_core(
        l,
        r,
        out.as_slice_mut().expect("fresh array is contiguous"),
        1.0,
        0.0,
    )?;
    if scale != 1.0 {
        out.mapv_inplace(|x| x * scale);
    }
    Ok(out)
}

/// One side of a binary contraction: the operand and the positions of its
/// batch, free and contracted axes.
struct Side<'a, 'b> {
    op: ArrayViewD<'a, f64>,
    batch: &'b [usize],
    free: &'b [usize],
    contr: &'b [usize],
}

fn group_extent(op: &ArrayViewD<f64>, axes: &[usize]) -> usize {
    axes.iter().map(|&ax| op.shape()[ax]).product::<usize>()
}

/// `out = alpha * L.R + beta * out` for one binary contraction, where `out` is
/// the contiguous result buffer in (batch, left-free, right-free) order.
///
/// Dispatch, in order:
///
/// 1. a zero-extent operand: an empty sum, `out = beta * out`;
/// 2. no contracted extent (`k == 1`): an element-wise / broadcast product (a
///    Hadamard when there are no free extents either, otherwise an outer
///    product per batch slice) — no GEMM, nothing to sum;
/// 3. no free extent on either side (`m == n == 1`): a batched dot;
/// 4. no batch: one GEMM, row-banded over rayon when large;
/// 5. batches of GEMMs, rayon over the batch when the slices are small.
fn contract_core(
    l: Side,
    r: Side,
    out: &mut [f64],
    alpha: f64,
    beta: f64,
) -> Result<(), TensorError> {
    // Shared-axis extents first, so the empty shortcut below cannot hide a
    // mismatch (the macro path has no other run-time extent check).
    let pairs = l
        .batch
        .iter()
        .zip(r.batch)
        .chain(l.contr.iter().zip(r.contr));
    for (&lp, &rp) in pairs {
        let (ln, rn) = (l.op.shape()[lp], r.op.shape()[rp]);
        if ln != rn {
            return Err(TensorError::ContractedDimMismatch {
                left: ln,
                right: rn,
            });
        }
    }
    // A zero-extent axis: every output element is an empty sum (or the output
    // is itself empty). A reshape cannot take empty views and would panic.
    if l.op.is_empty() || r.op.is_empty() {
        scale_buffer(out, beta);
        return Ok(());
    }
    let nb = group_extent(&l.op, l.batch);
    let (lf, lc) = (group_extent(&l.op, l.free), group_extent(&l.op, l.contr));
    let (rc, rf) = (group_extent(&r.op, r.contr), group_extent(&r.op, r.free));
    if lc != rc {
        return Err(TensorError::ContractedDimMismatch {
            left: lc,
            right: rc,
        });
    }
    let got = nb * lf * rf;
    if got != out.len() {
        return Err(TensorError::OutputReshape {
            got,
            want: out.len().max(1),
        });
    }

    // (batch, free, contr) and (batch, contr, free), strided views onto the
    // callers' data where the axis groups allow it.
    // An unbatched dot (`ai,ai->`) stays on dgemm, as it always has: the
    // dedicated dot kernel's k order differs from dgemm's.
    let dot = lf == 1 && rf == 1 && nb > 1;
    let blas = lc != 1 && !dot;
    let l3 = operand3(l.op, l.batch, l.free, l.contr, blas, "left");
    let r3 = operand3(r.op, r.batch, r.contr, r.free, blas, "right");
    let (l3, r3) = (l3.view(), r3.view());

    if lc == 1 {
        if lf == 1 && rf == 1 {
            hadamard_into(&l3, &r3, out, alpha, beta);
        } else {
            outer_into(&l3, &r3, out, alpha, beta);
        }
    } else if dot {
        batched_dot_into(&l3, &r3, out, alpha, beta);
    } else if nb == 1 {
        let mut o2 = ndarray::ArrayViewMut2::from_shape((lf, rf), out).expect("out is lf*rf");
        gemm_row_banded_ab(
            alpha,
            &l3.index_axis(ndarray::Axis(0), 0),
            &r3.index_axis(ndarray::Axis(0), 0),
            beta,
            &mut o2,
        );
    } else {
        let mut o3 =
            ndarray::ArrayViewMut3::from_shape((nb, lf, rf), out).expect("out is nb*lf*rf");
        batched_gemm(alpha, &l3, &r3, beta, &mut o3);
    }
    Ok(())
}

/// `out *= beta` with BLAS semantics: `beta == 0` writes zeros without reading
/// (NaN-safe), `beta == 1` is a no-op.
pub(crate) fn scale_buffer(out: &mut [f64], beta: f64) {
    if beta == 0.0 {
        out.fill(0.0);
    } else if beta != 1.0 {
        out.iter_mut().for_each(|x| *x *= beta);
    }
}

/// `*o = alpha * v + beta * *o`, never reading `*o` when `beta == 0`. For
/// `alpha == 1, beta == 0` this is exactly `v`.
#[inline(always)]
fn axpby(alpha: f64, v: f64, beta: f64, o: &mut f64) {
    *o = if beta == 0.0 {
        alpha * v
    } else {
        alpha * v + beta * *o
    };
}

/// Minimum element count before a bandwidth-bound kernel (copy, element-wise,
/// batched dot) is fanned out over rayon; below it the dispatch costs more
/// than the loop.
const PAR_KERNEL_MIN_ELEMS: usize = 1 << 16;

/// Whether a kernel of `work` elements should use rayon: large enough, a pool
/// with more than one worker, and not already inside a parallel region (the
/// enclosing region owns the threads).
fn par_ok(work: usize) -> bool {
    work >= PAR_KERNEL_MIN_ELEMS
        && rayon::current_num_threads() >= 2
        && rayon::current_thread_index().is_none()
}

/// `out[b] = alpha * l[b] * r[b] + beta * out[b]` for the (nb, 1, 1) x
/// (nb, 1, 1) views of a contraction with no free and no contracted extent
/// (`ij,ij->ij`). A single rounding of the product when `alpha == 1`.
fn hadamard_into(
    l3: &ArrayView3<f64>,
    r3: &ArrayView3<f64>,
    out: &mut [f64],
    alpha: f64,
    beta: f64,
) {
    use ndarray::Axis;
    use rayon::prelude::*;
    let l1 = l3.index_axis(Axis(2), 0).index_axis_move(Axis(1), 0);
    let r1 = r3.index_axis(Axis(2), 0).index_axis_move(Axis(1), 0);
    let mut o1 = ndarray::ArrayViewMut1::from_shape(out.len(), out).expect("1-d out");
    if par_ok(o1.len()) {
        let chunk = o1
            .len()
            .div_ceil(rayon::current_num_threads() * 4)
            .max(4096);
        let mut parts: Vec<_> = o1
            .axis_chunks_iter_mut(Axis(0), chunk)
            .zip(l1.axis_chunks_iter(Axis(0), chunk))
            .zip(r1.axis_chunks_iter(Axis(0), chunk))
            .collect();
        parts
            .par_iter_mut()
            .for_each(|((o, l), r)| hadamard_chunk(o, l, r, alpha, beta));
    } else {
        hadamard_chunk(&mut o1, &l1, &r1, alpha, beta);
    }
}

fn hadamard_chunk(
    o: &mut ndarray::ArrayViewMut1<f64>,
    l: &ndarray::ArrayView1<f64>,
    r: &ndarray::ArrayView1<f64>,
    alpha: f64,
    beta: f64,
) {
    ndarray::Zip::from(o)
        .and(l)
        .and(r)
        .for_each(|o, &x, &y| axpby(alpha, x * y, beta, o));
}

/// `out[b, i, j] = alpha * l[b, i] * r[b, j] + beta * out[b, i, j]`: the
/// `k == 1` product with free extents on at least one side (`ia,ib->iab`,
/// `ia,jb->iajb`). One multiplication per element, so identical to the 1-deep
/// GEMM it replaces when `alpha == 1, beta == 0`; parallel over output rows.
fn outer_into(l3: &ArrayView3<f64>, r3: &ArrayView3<f64>, out: &mut [f64], alpha: f64, beta: f64) {
    use ndarray::Axis;
    use rayon::prelude::*;
    let (_, lf, _) = l3.dim();
    let rf = r3.dim().2;
    let l2 = l3.index_axis(Axis(2), 0); // (nb, lf)
    let r2 = r3.index_axis(Axis(1), 0); // (nb, rf)
    let row = |idx: usize, o: &mut [f64]| {
        let (b, i) = (idx / lf, idx % lf);
        let x = l2[[b, i]];
        let rr = r2.index_axis(Axis(0), b);
        match rr.as_slice() {
            Some(rs) => {
                for (o, &y) in o.iter_mut().zip(rs) {
                    axpby(alpha, x * y, beta, o);
                }
            }
            None => {
                for (o, &y) in o.iter_mut().zip(rr.iter()) {
                    axpby(alpha, x * y, beta, o);
                }
            }
        }
    };
    let rows_per_task = (PAR_KERNEL_MIN_ELEMS / rf.max(1)).max(1);
    if par_ok(out.len()) {
        out.par_chunks_mut(rows_per_task * rf)
            .enumerate()
            .for_each(|(t, chunk)| {
                for (j, o) in chunk.chunks_mut(rf).enumerate() {
                    row(t * rows_per_task + j, o);
                }
            });
    } else {
        for (idx, o) in out.chunks_mut(rf).enumerate() {
            row(idx, o);
        }
    }
}

/// The fewest batch elements for which [`batched_dot_into`] adds whole batch
/// rows. Below it an operand it cannot read in place is gathered instead, so
/// the copies of a contraction change here.
pub(crate) const BATCH_ROW_MIN: usize = 64;

/// Whether a batched dot of `(nb, k)` operands with these `(batch, k)` strides
/// adds whole batch rows, one per `k` (both batch axes unit-stride, and not
/// both `k` axes), instead of a dot product per batch element.
fn dot_adds_batch_rows((nb, k): (usize, usize), l: (isize, isize), r: (isize, isize)) -> bool {
    let unit_k = |s: (isize, isize)| s.1 == 1 || k == 1;
    let unit_b = |s: (isize, isize)| s.0 == 1 || nb == 1;
    nb >= BATCH_ROW_MIN && !(unit_k(l) && unit_k(r)) && unit_b(l) && unit_b(r)
}

/// `out[b] = alpha * sum_k l[b, k] * r[b, k] + beta * out[b]`: a batch of dot
/// products (`ijab,ijab->ij`, `kij,kij->ij`), the contraction with no free
/// extent on either side.
///
/// Three layouts, picked from the operands' strides so the common ones copy
/// nothing:
///
/// - both contracted axes unit-stride (`ijab,ijab->ij`): per-batch contiguous
///   dot, rayon over batch rows;
/// - both batch axes unit-stride (`kij,kij->ij`): accumulate whole k-rows
///   into the batch vector (the k loop outside, unit-stride inside), rayon
///   over batch chunks;
/// - anything else: the operand that does not fit is gathered into a
///   contiguous `(batch, k)` copy first.
///
/// The k order is this function's own (8-lane partial sums), not dgemm's; it
/// is the same for every thread count.
fn batched_dot_into(
    l3: &ArrayView3<f64>,
    r3: &ArrayView3<f64>,
    out: &mut [f64],
    alpha: f64,
    beta: f64,
) {
    use ndarray::Axis;
    use rayon::prelude::*;
    let l2 = l3.index_axis(Axis(1), 0); // (nb, k)
    let r2 = r3.index_axis(Axis(2), 0); // (nb, k)
    let (nb, k) = l2.dim();
    let unit_k = |v: &ndarray::ArrayView2<f64>| v.strides()[1] == 1 || k == 1;
    let strides = |v: &ndarray::ArrayView2<f64>| (v.strides()[0], v.strides()[1]);
    let parallel = par_ok(nb.saturating_mul(k));

    if dot_adds_batch_rows((nb, k), strides(&l2), strides(&r2)) {
        // (k, nb) with the batch unit-stride: add whole rows.
        let (lt, rt) = (l2.t(), r2.t());
        let chunk = if parallel {
            nb.div_ceil(rayon::current_num_threads() * 4).max(2048)
        } else {
            nb
        };
        let work = |(c, o): (usize, &mut [f64])| {
            let b0 = c * chunk;
            let w = o.len();
            let mut part = vec![0.0f64; w];
            let mut acc = vec![0.0f64; w];
            let mut k0 = 0;
            while k0 < k {
                let k1 = (k0 + GEMM_K_BLOCK).min(k);
                part.iter_mut().for_each(|p| *p = 0.0);
                for kk in k0..k1 {
                    let lr = lt.index_axis(Axis(0), kk);
                    let rr = rt.index_axis(Axis(0), kk);
                    let ls = lr.slice(ndarray::s![b0..b0 + w]);
                    let rs = rr.slice(ndarray::s![b0..b0 + w]);
                    ndarray::Zip::from(&mut part[..])
                        .and(&ls)
                        .and(&rs)
                        .for_each(|p, &x, &y| *p += x * y);
                }
                acc.iter_mut().zip(&part).for_each(|(a, p)| *a += p);
                k0 = k1;
            }
            for (o, a) in o.iter_mut().zip(&acc) {
                axpby(alpha, *a, beta, o);
            }
        };
        if parallel {
            out.par_chunks_mut(chunk).enumerate().for_each(work);
        } else {
            out.chunks_mut(chunk).enumerate().for_each(work);
        }
        return;
    }

    // Row dots over contiguous k. Gather an operand that is not unit-stride in
    // k (a parallel gather for large ones) before the loop.
    let (lo, ro);
    let lv = if unit_k(&l2) {
        l2
    } else {
        lo = permute_to_owned(l2.into_dyn())
            .into_dimensionality::<ndarray::Ix2>()
            .expect("gathered (nb, k)");
        lo.view()
    };
    let rv = if unit_k(&r2) {
        r2
    } else {
        ro = permute_to_owned(r2.into_dyn())
            .into_dimensionality::<ndarray::Ix2>()
            .expect("gathered (nb, k)");
        ro.view()
    };
    let row = |b: usize, o: &mut f64| {
        let x = lv.index_axis(Axis(0), b);
        let y = rv.index_axis(Axis(0), b);
        let (xs, ys) = match (x.as_slice(), y.as_slice()) {
            (Some(xs), Some(ys)) => (xs, ys),
            _ => unreachable!("rows are unit-stride in k by construction"),
        };
        axpby(alpha, dot_kernel(xs, ys), beta, o);
    };
    if parallel {
        out.par_iter_mut().enumerate().for_each(|(b, o)| row(b, o));
    } else {
        out.iter_mut().enumerate().for_each(|(b, o)| row(b, o));
    }
}

/// `sum_i x[i] * y[i]` over contiguous slices: 8 independent partial sums (so
/// the loop vectorizes and the dependent-add latency is hidden), folded in a
/// fixed order. The result is a function of the data alone.
#[inline]
fn dot_kernel(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let (xs, _) = x.as_chunks::<8>();
    let (ys, _) = y.as_chunks::<8>();
    let n8 = xs.len() * 8;
    let mut acc = [0.0f64; 8];
    for (cx, cy) in xs.iter().zip(ys) {
        for l in 0..8 {
            acc[l] += cx[l] * cy[l];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for i in n8..x.len() {
        s += x[i] * y[i];
    }
    s
}

/// One GEMM per batch slice, through the same engine as the unbatched path:
/// `out[b] = alpha * l[b] . r[b] + beta * out[b]`.
///
/// - A slice large enough to band (>= [`PAR_GEMM_MIN_FLOPS`]) goes through
///   [`gemm_row_banded_ab`], exactly what [`einsum_binary`] calls for it:
///   device GEMM when configured, rayon row bands otherwise, serial k-blocked
///   below.
/// - Small slices: rayon over the BATCH axis when the whole product clears the
///   same threshold, each slice the serial [`gemm_kblocked_ab`] with BLAS
///   pinned to 1 — disjoint output slices, no cross-slice accumulation, so
///   bit-identical to the serial loop. Otherwise the serial loop with the
///   caller's opt-in BLAS count (the pre-existing behaviour).
///
/// The operands are strided views (`operand3`), so a slice whose matrices are
/// transposed in memory (`Pia,Pib->Pab`: left is `(P, i, a)` read as `a x i`)
/// is a transposed dgemm over the caller's data, not a gathered copy.
fn batched_gemm(
    alpha: f64,
    l3: &ArrayView3<f64>,
    r3: &ArrayView3<f64>,
    beta: f64,
    o3: &mut ndarray::ArrayViewMut3<f64>,
) {
    use ndarray::Axis;
    use rayon::prelude::*;
    let (nb, m, k) = l3.dim();
    let n = r3.dim().2;
    let slice_flops = 2usize.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    if slice_flops >= PAR_GEMM_MIN_FLOPS {
        for b in 0..nb {
            let mut ob = o3.index_axis_mut(Axis(0), b);
            gemm_row_banded_ab(
                alpha,
                &l3.index_axis(Axis(0), b),
                &r3.index_axis(Axis(0), b),
                beta,
                &mut ob,
            );
        }
        return;
    }
    let parallel = nb >= 2
        && slice_flops.saturating_mul(nb) >= PAR_GEMM_MIN_FLOPS
        && rayon::current_num_threads() >= 2
        && rayon::current_thread_index().is_none();
    if parallel {
        // Literal 1, evaluated on the caller before the fan-out (see
        // `gemm_row_banded_ab` for why it must not be `opt_in_blas_threads()`).
        // ndarray's own `rayon` feature is off in this workspace (see
        // `gemm_row_banded_ab`): drive rayon over a Vec of disjoint slice views.
        let mut slices: Vec<ndarray::ArrayViewMut2<f64>> = o3.axis_iter_mut(Axis(0)).collect();
        with_blas_threads(1, || {
            slices.par_iter_mut().enumerate().for_each(|(b, ob)| {
                gemm_kblocked_ab(
                    alpha,
                    &l3.index_axis(Axis(0), b),
                    &r3.index_axis(Axis(0), b),
                    beta,
                    ob,
                );
            });
        });
        return;
    }
    // One resolve + set/restore for the whole loop rather than per slice.
    with_blas_threads(opt_in_blas_threads(), || {
        for b in 0..nb {
            let mut ob = o3.index_axis_mut(Axis(0), b);
            gemm_kblocked_ab(
                alpha,
                &l3.index_axis(Axis(0), b),
                &r3.index_axis(Axis(0), b),
                beta,
                &mut ob,
            );
        }
    });
}

/// Contraction-axis block size for `gemm_kblocked`. Matches
/// `three_index_source.rs`'s `DRESS_K_BLOCK`, which the DF dressing work
/// (`eb895df`) measured as the accuracy knee.
pub const GEMM_K_BLOCK: usize = 128;

/// Contraction-axis block of the CPU engine (see [`gemm_kblocked_ab`]).
const K_BLOCK: usize = GEMM_K_BLOCK;

/// `out = left · right`, accumulating over the contraction axis in fixed
/// blocks of [`GEMM_K_BLOCK`] rather than as one full-k GEMM.
///
/// **This is chosen for ACCURACY first, and reproducibility falls out of it.**
///
/// Blocking the k-axis is coarse pairwise summation: each block's partial
/// product is formed independently and the blocks are then added, so rounding
/// error grows like log(k/blk) instead of k. Measured against a
/// Neumaier-compensated reference (`benchmarks/harness/examples/
/// gemm_accuracy_vs_threads.rs`), max |error| over the product:
///
/// ```text
///   m=200 k=4000 n=200     full-k GEMM 1.421e-14    k-blocked(128) 1.066e-14   1.33x better
///   m=400 k=2000 n=400     full-k GEMM 1.121e-14    k-blocked(128) 7.994e-15   1.40x better
///   m=100 k=8000 n=100     full-k GEMM 1.954e-14    k-blocked(128) 1.776e-14   1.10x better
/// ```
///
/// The same measurement corrected an earlier misconception worth recording:
/// **threading dgemm does NOT cost accuracy.** At 1 vs 12 OpenBLAS threads the
/// max error is *identical* (1.421e-14 both, and at k=8000 the threaded result
/// is marginally BETTER at 1.821e-14 vs 1.954e-14) — only the bit pattern
/// moves. So the reflex "don't thread, it breaks determinism" was defending
/// the *serial full-k* order, which is neither the fastest nor the most
/// accurate of the candidates. Accuracy and reproducibility are separate
/// properties here, and this function buys the first one unconditionally.
///
/// **It does NOT buy the second, and that was a wrong hypothesis worth
/// recording.** Fixing the block boundaries in our own code does not make the
/// product thread-independent, because OpenBLAS also parallelizes over m/n —
/// not only over k — so it still splits work *inside* a 128-wide block.
/// Measured directly (k-blocked at 1 vs 4 vs 12 threads, compared to each
/// other rather than to serial full-k): bit-identical in only 1 of 6 cases.
/// End-to-end, CCSD across `FERRIC_BLAS_THREADS` 1/2/4/6/8/12 still shows 4
/// distinct bit patterns with the same 5-ulp spread as before. Anyone wanting
/// bit-reproducible threaded GEMM needs a reproducible BLAS, not blocking.
///
/// Larger blocks are not uniformly better or worse (256/512 measured at or
/// slightly above full-k); 128 is the knee that `eb895df` independently landed
/// on for the DF dressing, so both paths now share one constant and one
/// rationale.
fn gemm_kblocked_ab(
    alpha: f64,
    left: &ndarray::ArrayView2<f64>,
    right: &ndarray::ArrayView2<f64>,
    beta: f64,
    out: &mut ndarray::ArrayViewMut2<f64>,
) {
    gemm_blocked(alpha, left, right, beta, out, K_BLOCK);
}

/// [`gemm_kblocked_ab`] with an explicit block width (the sweep test's knob).
fn gemm_blocked(
    alpha: f64,
    left: &ndarray::ArrayView2<f64>,
    right: &ndarray::ArrayView2<f64>,
    beta: f64,
    out: &mut ndarray::ArrayViewMut2<f64>,
    block: usize,
) {
    let k = left.ncols();
    if k <= block {
        general_mat_mul(alpha, left, right, beta, out);
        return;
    }
    let mut k0 = 0;
    while k0 < k {
        let k1 = (k0 + block).min(k);
        let lb = left.slice(ndarray::s![.., k0..k1]);
        let rb = right.slice(ndarray::s![k0..k1, ..]);
        // The caller's beta on the first block (initializes `out` when it is
        // 0), 1 thereafter, so the blocks accumulate in ascending-k order --
        // fixed, and independent of how many threads OpenBLAS uses inside
        // each block. alpha scales every block's product.
        let b = if k0 == 0 { beta } else { 1.0 };
        general_mat_mul(alpha, &lb, &rb, b, out);
        k0 = k1;
    }
}

/// `out = left . right`, the unit-alpha, zero-beta [`gemm_kblocked_ab`].
#[cfg(test)]
fn gemm_kblocked(
    left: &ndarray::ArrayView2<f64>,
    right: &ndarray::ArrayView2<f64>,
    out: &mut ndarray::ArrayViewMut2<f64>,
) {
    gemm_kblocked_ab(1.0, left, right, 0.0, out);
}

/// Number of output ROWS per rayon band in [`gemm_row_banded`].
///
/// Smallest band width worth using. Below this a band's GEMM stops being
/// cache-blocked: it re-streams the whole `right` operand with no reuse.
/// Measured at `RAYON_NUM_THREADS=1`, where banding can only cost, width 16 on
/// a 2500³ product runs at **0.35x** of the unbanded GEMM and width 32 at
/// 0.55x. See `gemm_band_width_sweep` (`--ignored`).
const GEMM_ROW_BAND_MIN: usize = 32;

/// Largest band width worth using: past this a band is big enough that BLAS is
/// already blocking inside it, and widening further only starves workers.
const GEMM_ROW_BAND_MAX: usize = 256;

/// **THE bit-identity invariant of the whole banded path: a band width must be
/// EVEN.**
///
/// Splitting a GEMM by rows is mathematically exact — row `i` of `A·B` depends
/// only on row `i` of `A` — but OpenBLAS does not honor that at the bit level.
/// Its dgemm microkernel unrolls the `m` axis by 2, so a band with an ODD row
/// count leaves a 1-row remainder that is finished by a different code path
/// whose k-accumulation order differs. The effect is large, not a last-ulp
/// wobble: max deviation 3.3e-2 on the probe data.
///
/// This was measured exhaustively, not assumed. For every band width `1..=m` on
/// three shapes (301x1000x97, 128x2000x64, 65x3000x33), compared bitwise
/// against the unbanded product (`every_band_width_bit_identity_map`):
///
/// ```text
///   EVEN widths that differed:      []      (none, on any shape)
///   ODD widths that were identical: only the degenerate ones that produce
///                                   no actual split (width == m, or 127 on
///                                   m=128 where the 1-row tail merges back)
/// ```
///
/// Checking only powers of two — which all pass — would conclude
/// "any width >= 2 is safe", which is wrong; the exhaustive map shows it. Do not narrow this test back to a sample.
///
/// Because *every* even width is bit-identical, the width is a pure
/// PERFORMANCE knob and may therefore depend on the worker count (see
/// [`row_band_width`]) without affecting any result. This is a genuine
/// difference from `ferric_scf::reduce`, where the band width changes the FOLD
/// ORDER and so must be shape-pure: a row band accumulates nothing across
/// bands, so there is no order to change.
const fn is_valid_band_width(w: usize) -> bool {
    w.is_multiple_of(2)
}

/// Band width for an `m`-row output on a machine with `workers` rayon threads.
///
/// Aims for ~4 bands per worker (enough for rayon to load-balance without
/// making bands so thin they lose cache blocking), then clamps into
/// `[GEMM_ROW_BAND_MIN, GEMM_ROW_BAND_MAX]` and **rounds UP to even** — the
/// bit-identity invariant ([`is_valid_band_width`]).
///
/// Depending on `workers` is safe here ONLY because every even width gives a
/// bit-identical answer; it changes how the work is divided, never the result.
/// [`row_band_bounds`] additionally guarantees no band is left 1 row wide.
fn row_band_width(m: usize, workers: usize) -> usize {
    let target_bands = workers.max(1).saturating_mul(4);
    let w = m.div_ceil(target_bands);
    let w = w.clamp(GEMM_ROW_BAND_MIN, GEMM_ROW_BAND_MAX);
    // Round up to even. The invariant, not a nicety.
    let w = w + (w % 2);
    debug_assert!(is_valid_band_width(w));
    w
}

/// Row-band boundaries for an `m`-row output at band width `width`.
///
/// Two rules, both load-bearing for bit-identity rather than performance:
///  1. `width` must be EVEN — see [`is_valid_band_width`].
///  2. No band may be left 1 row wide. A lone trailing row is the degenerate
///     `m == 1` GEMM, which OpenBLAS dispatches differently; it is absorbed
///     into the preceding band, making that band `width + 1` rows.
///
/// Rule 2 makes the final band ODD, which rule 1 would seem to forbid. It does
/// not, and this was MEASURED rather than reasoned: the parity effect comes
/// from how the microkernel finishes a band's own row remainder, and a merged
/// `width + 1` tail is bit-identical to the unbanded product on every shape and
/// width tested. `every_even_band_width_is_bit_identical` runs these exact
/// production bounds (and asserts the merged case is actually reachable, so the
/// check cannot pass vacuously).
fn row_band_bounds(m: usize, width: usize) -> Vec<(usize, usize)> {
    debug_assert!(
        is_valid_band_width(width),
        "band width {width} must be even"
    );
    let mut bounds = Vec::new();
    let mut r0 = 0;
    while r0 < m {
        let mut r1 = (r0 + width).min(m);
        // A 1-row trailing band would be odd-width and change that row's bits.
        // Absorb it into this band.
        if m - r1 == 1 {
            r1 = m;
        }
        bounds.push((r0, r1));
        r0 = r1;
    }
    bounds
}

/// Minimum FLOP count (2·m·n·k) before row-banding a GEMM over rayon is worth
/// the dispatch cost. Mirrors the [`PAR_PERMUTE_MIN_ELEMS`] convention: below
/// this the whole product is a few tens of microseconds serially and the fan-out
/// loses. Calibrated from the measured single-thread GEMM rate on this box
/// (~30-38 GFLOP/s): 4 MFLOP is ~0.1 ms, comfortably above rayon's few-µs
/// dispatch. Measured crossover (see the benchmark table in the commit) sits
/// below this, so the threshold is conservative.
const PAR_GEMM_MIN_FLOPS: usize = 4 << 20;

/// Device branch of [`gemm_row_banded`]. Returns `true` when the product was
/// computed on the GPU. Every "no" after the mode/device gate is counted in
/// `ferric_core::gpu::stats`, so a path that is configured on but never taken
/// is visible to a test (`gemm_f64` itself records nothing on error).
///
/// Rules, in order: mode not `off` and a device `Ready`; not inside a rayon
/// worker (one handle, one stream; fan-in is Phase 5); FLOPs at or above
/// `FERRIC_GPU_MIN_FLOPS`; the device pool admits operands+result and both
/// operands are in an accepted layout (both reported by `gemm_f64`). Any CUDA
/// error, including an allocation failure the pool did not foresee, falls back
/// too.
///
/// On `Err` the CPU path that follows is unchanged and overwrites `out`
/// completely: `gemm_f64` writes `out` only in its final device-to-host copy,
/// and the CPU k-blocked GEMM starts with `beta = 0`, so no partial device
/// data can survive.
#[cfg(feature = "gpu")]
fn try_device_gemm(
    left: &ndarray::ArrayView2<f64>,
    right: &ndarray::ArrayView2<f64>,
    out: &mut ndarray::ArrayViewMut2<f64>,
) -> bool {
    use ferric_core::gpu::stats::{note_cpu, note_cpu_detail, CpuReason};
    use ferric_core::gpu::{device::GpuError, GpuMode, GpuStatus};

    let settings = ferric_core::gpu::settings();
    if settings.mode == GpuMode::Off {
        return false;
    }
    let GpuStatus::Ready(info) = ferric_core::gpu::status() else {
        return false;
    };
    if rayon::current_thread_index().is_some() {
        note_cpu(CpuReason::InsideRayonWorker);
        return false;
    }
    let (m, k, n) = (left.nrows(), left.ncols(), right.ncols());
    let flops = 2usize.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    if flops < settings.min_flops {
        note_cpu(CpuReason::BelowThreshold);
        return false;
    }
    let Some(pool) = ferric_core::gpu::pool() else {
        return false;
    };
    let Ok(dev) = ferric_core::gpu::device::device(info.ordinal) else {
        note_cpu(CpuReason::CudaError);
        return false;
    };
    match ferric_core::gpu::gemm::gemm_f64(&dev, &pool, left, right, out, GEMM_K_BLOCK) {
        Ok(()) => true,
        Err(GpuError::PoolFull { .. }) => {
            note_cpu(CpuReason::PoolFull);
            false
        }
        Err(GpuError::Layout(_)) => {
            note_cpu(CpuReason::Layout);
            false
        }
        Err(e) => {
            note_cpu_detail(CpuReason::CudaError, &format!("{m}x{k}x{n}: {e}"));
            false
        }
    }
}

/// `out = alpha * left · right + beta * out`, computed by [`gemm_kblocked_ab`] on disjoint bands of
/// output ROWS in parallel.
///
/// **Bit-identical to the serial [`gemm_kblocked`]**, and therefore independent
/// of thread count. Three facts, the third of which is empirical and was NOT
/// obvious:
///
///  1. Row `i` of `left · right` depends only on row `i` of `left` and on
///     `right` — no output element's value depends on which other rows are
///     computed alongside it. Restricting the GEMM to a row slab does not
///     change any element's k-summation order: each band runs the SAME
///     ascending-k block loop over the SAME `GEMM_K_BLOCK` boundaries.
///  2. The bands partition `0..m` into disjoint contiguous ranges, so every
///     output element is written by exactly one worker. There is no
///     accumulation ACROSS workers, hence no reduction tree whose shape could
///     depend on the worker count. This is the same disjoint-write argument
///     [`permute_to_owned`] already relies on, applied to a GEMM.
///  3. **(1) is a statement about MATHEMATICS, and OpenBLAS does not honor it
///     unconditionally.** Its dgemm microkernel unrolls the `m` axis by 2, so
///     a band with an ODD row count finishes its last row on a different code
///     path whose k-accumulation order differs. The effect is large (max dev
///     3.3e-2), not a last-ulp wobble. The exactness anchor caught it on the
///     very first run (m=33 banded 32+1: exactly the 1-row tail differed).
///
///     The invariant is therefore **every band must have an EVEN row count**,
///     enforced by [`is_valid_band_width`] + [`row_band_bounds`]'s 1-row-tail
///     merge, and verified exhaustively over every width `1..=m` on three
///     shapes by `every_even_band_width_is_bit_identical` (even widths: zero
///     differences anywhere; odd widths: differ).
///
/// **Band boundaries need NOT be a pure function of shape here, and are not.**
/// [`row_band_width`] takes the worker count, which is a deliberate departure
/// from the `ferric_scf::reduce` / `ferric_cc::ccsd_t` house rule — and it is
/// safe for a reason that does not apply there: those band widths change the
/// FOLD ORDER of an accumulation, whereas a row band accumulates nothing across
/// bands, so per (3) any even width yields the identical bit pattern. The width
/// only decides how work is divided. `row_banded_gemm_is_thread_count_independent`
/// pins that by running every worker count's actual bounds and requiring one
/// bit pattern.
///
/// Adapting the width to the worker count is not gold-plating: a fixed width
/// cannot serve both ends. Measured at width 32, one worker on a 2500³ product
/// runs at **0.55x** of the unbanded GEMM (thin bands lose cache blocking),
/// while at width 256 twelve workers lose the small/medium shapes entirely
/// (400-row case 0.97x vs 2.64x at width 32).
///
/// **OpenBLAS is pinned to 1 inside the region.** `with_blas_threads(1, ..)` is
/// evaluated on the CALLER thread, before the `par_iter`, so it must be the
/// literal `1` — calling `opt_in_blas_threads()` here would return the user's
/// `FERRIC_BLAS_THREADS` (its rayon-worker self-guard only fires when called
/// FROM a worker) and raise the global count for the whole parallel region,
/// which is the rayon×OpenBLAS oversubscription / worker-stack-overflow hazard
/// documented in `ferric-core/src/blas_threads.rs`. `ferric_cc::ccsd_t` avoids the same bug.
///
/// **No per-worker allocation.** Workers write disjoint mutable views of the
/// caller's existing `out`; nothing is allocated per band, so the memory story
/// is unchanged from the serial path.
///
/// Below [`PAR_GEMM_MIN_FLOPS`], or when there is at most one band, or when
/// already running inside a rayon worker (an enclosing parallel region owns the
/// threads — nesting would oversubscribe), this degrades to the serial
/// [`gemm_kblocked`] with the caller's existing opt-in BLAS behavior intact.
fn gemm_row_banded_ab(
    alpha: f64,
    left: &ndarray::ArrayView2<f64>,
    right: &ndarray::ArrayView2<f64>,
    beta: f64,
    out: &mut ndarray::ArrayViewMut2<f64>,
) {
    use rayon::prelude::*;

    // The device GEMM computes a plain product (no alpha/beta).
    #[cfg(feature = "gpu")]
    if alpha == 1.0 && beta == 0.0 && try_device_gemm(left, right, out) {
        return;
    }

    let (m, k) = (left.nrows(), left.ncols());
    let n = right.ncols();
    let workers = rayon::current_num_threads();
    let width = row_band_width(m, workers);
    let flops = 2usize.saturating_mul(m).saturating_mul(n).saturating_mul(k);
    let serial = flops < PAR_GEMM_MIN_FLOPS
        || m <= width
        // One worker: banding can only lose. A band is a strictly worse-blocked
        // GEMM than the whole product, so with no concurrency to buy back the
        // lost cache reuse it is pure overhead — measured 0.55x at width 32 on
        // 2500³, and still 0.93x at width 256. Safe to branch on the worker
        // count because every even width is bit-identical (see
        // `is_valid_band_width`), so this changes only speed, never the answer.
        || workers < 2
        // Already inside a parallel region: the enclosing rayon region owns the
        // threads and this GEMM is one of many running concurrently. Banding
        // here would nest par_iter inside par_iter for no gain.
        || rayon::current_thread_index().is_some();
    if serial {
        // Preserve the EXISTING opt-in BLAS behavior for the serial path
        // (default: the rayon pool size, and forced back to 1
        // by the resolver's own guard when this runs on a rayon worker).
        with_blas_threads(opt_in_blas_threads(), || {
            gemm_kblocked_ab(alpha, left, right, beta, out)
        });
        return;
    }

    // Split `out` into the disjoint row bands `row_band_bounds` prescribes.
    // Bands are not uniformly wide (the 1-row-tail merge), so peel them off the
    // front with successive `split_at(Axis(0), ..)` calls — each yields two
    // non-aliasing halves, and we keep the left one as a band.
    //
    // `ndarray`'s own `rayon` feature is not enabled in this workspace (see
    // `permute_to_owned`), so we drive rayon over a `Vec` of these DISJOINT,
    // non-aliasing `ArrayViewMut2`s. That adds no tensor allocation — the Vec
    // holds ~m/32 view headers (pointer + shape + strides), not data.
    let bounds = row_band_bounds(m, width);
    let mut bands: Vec<ndarray::ArrayViewMut2<f64>> = Vec::with_capacity(bounds.len());
    {
        let mut rest = out.view_mut();
        for &(r0, r1) in &bounds {
            let (head, tail) = rest.split_at(ndarray::Axis(0), r1 - r0);
            bands.push(head);
            rest = tail;
        }
        debug_assert_eq!(
            rest.nrows(),
            0,
            "row bands must cover every output row exactly once"
        );
    }
    with_blas_threads(1, || {
        bands
            .par_iter_mut()
            .zip(bounds.par_iter())
            .for_each(|(band, &(r0, r1))| {
                let lb = left.slice(ndarray::s![r0..r1, ..]);
                gemm_kblocked_ab(alpha, &lb, right, beta, band);
            });
    });
}

/// `out = left . right`, the unit-alpha, zero-beta [`gemm_row_banded_ab`].
#[cfg(test)]
fn gemm_row_banded(
    left: &ndarray::ArrayView2<f64>,
    right: &ndarray::ArrayView2<f64>,
    out: &mut ndarray::ArrayViewMut2<f64>,
) {
    gemm_row_banded_ab(1.0, left, right, 0.0, out);
}

/// Minimum element count before the permutation copy is worth fanning out over
/// rayon. Below this the dispatch overhead dominates a copy that is only a few
/// microseconds serially.
///
/// Calibrated on the measured copy rate (~2.5 GB/s single-threaded, i.e.
/// ~3e8 f64/s): 1<<16 elements is ~0.2 ms of work, comfortably above rayon's
/// few-µs dispatch cost while still catching every production-scale
/// contraction. Small unit-test tensors stay on the serial path.
const PAR_PERMUTE_MIN_ELEMS: usize = 1 << 16;

/// Copy `permuted` into a fresh C-contiguous array, fanning the gather out over
/// rayon when the operand is large enough to pay for the dispatch.
///
/// This is the hot part of `einsum!`. 83% of the workspace's ~130 einsum specs
/// need at least one operand permuted before it can be viewed as a 2D matrix,
/// and the copy is a strided gather that ndarray performs single-threaded via
/// `as_standard_layout().into_owned()`. Measured on `ijcd,abcd->ijab` at
/// no=10: the copy is 47% of the contraction at nv=40 and **70% at nv=80** —
/// it is memory-bandwidth-bound and gets relatively WORSE with size, while the
/// GEMM beside it holds ~38 GFLOP/s.
///
/// Parallelism is over the outermost axis of the *output* (post-permutation)
/// array, so each worker writes a disjoint contiguous slab and reads a strided
/// slice of the source. No accumulation happens here — this is a pure data
/// movement — so unlike a reduction it is exactly bit-identical regardless of
/// thread count: every output element is written exactly once, by one worker,
/// with the same value. (Contrast the summation-order discipline that governs
/// the GEMM paths.)
///
/// BLAS is untouched: this is rayon-only, so it composes with the
/// `blas_threads` hazard model (rayon owns parallelism, OpenBLAS pinned to 1)
/// without needing a thread-count decision.
pub fn permute_to_owned(permuted: ndarray::ArrayViewD<f64>) -> ArrayD<f64> {
    use rayon::prelude::*;

    // Already contiguous in the requested order: ndarray hands back a view with
    // no copy at all, so there is nothing to parallelize.
    if permuted.is_standard_layout() {
        return permuted.to_owned();
    }
    let shape = permuted.shape().to_vec();
    let n: usize = shape.iter().product();
    if n < PAR_PERMUTE_MIN_ELEMS || shape.is_empty() || shape[0] < 2 {
        return permuted.as_standard_layout().into_owned();
    }

    // Fan out over the outermost axis by splitting the flat output buffer into
    // equal per-slab chunks. `ndarray`'s own `rayon` feature is not enabled in
    // this workspace, so rather than turn it on for every crate we drive rayon
    // over the raw output slice and re-view each chunk — the output IS standard
    // layout by construction, so slab `k` is exactly `chunk k` of the buffer.
    let n0 = shape[0];
    let slab: usize = shape[1..].iter().product::<usize>().max(1);
    let mut out = ArrayD::<f64>::zeros(IxDyn(&shape));
    let buf = out
        .as_slice_mut()
        .expect("freshly allocated ArrayD is contiguous");
    buf.par_chunks_mut(slab).enumerate().for_each(|(k, chunk)| {
        let src = permuted.index_axis(ndarray::Axis(0), k);
        // Each (n-1)-dim source slab is still strided; let ndarray's own
        // optimized assign drive the inner gather into the contiguous chunk.
        let mut dst = ndarray::ArrayViewMutD::from_shape(IxDyn(&shape[1..]), chunk)
            .expect("chunk length matches slab shape by construction");
        dst.assign(&src);
    });
    debug_assert_eq!(n0 * slab, permuted.len());
    out
}

/// A 3D operand `(group0, group1, group2)` for the kernels: either a strided
/// view onto the caller's data (no copy) or an owned, gathered array.
enum Operand3<'a> {
    /// Zero-copy: every axis group merged into one strided axis. A transposed
    /// group order is absorbed into dgemm's `transa`/`transb` flag.
    Borrowed(ArrayView3<'a, f64>),
    /// The axes were genuinely interleaved (or the strides unusable), so a
    /// gather into standard layout was unavoidable.
    Owned(ndarray::Array3<f64>),
}

impl Operand3<'_> {
    fn view(&self) -> ArrayView3<'_, f64> {
        match self {
            Operand3::Borrowed(v) => v.reborrow(),
            Operand3::Owned(a) => a.view(),
        }
    }
}

/// Merge the axes `axes` (outermost first, in the order the group lists
/// them) into ONE axis `(extent, stride)`, if their strides allow it: each
/// axis's stride must equal the stride times extent of the one inside it, i.e.
/// the group is a contiguous run of memory in that order. Extent-1 axes
/// merge with anything. `None` for a negative or zero stride on an axis that
/// is walked. An empty (or all extent-1) group is `(1, 1)`.
fn merge_group(shape: &[usize], strides: &[isize], axes: &[usize]) -> Option<(usize, isize)> {
    let mut merged: Option<(usize, isize)> = None;
    for &ax in axes.iter().rev() {
        let (n, s) = (shape[ax], strides[ax]);
        if n == 1 {
            continue;
        }
        if s <= 0 {
            return None;
        }
        merged = match merged {
            None => Some((n, s)),
            Some((len, inner)) if s == inner * len as isize => Some((len * n, inner)),
            Some(_) => return None,
        };
    }
    Some(merged.unwrap_or((1, 1)))
}

/// Whether a `(d1, s1) x (d2, s2)` matrix is one BLAS can read in place
/// (ndarray's own rule: one unit stride, the other at least the extent).
/// Extent-1 dimensions get a harmless stride so a vector or a scalar is never
/// refused for the stride of an axis that is not there.
fn blas_matrix(d1: usize, s1: isize, d2: usize, s2: isize) -> Option<(isize, isize)> {
    let (mut s1, mut s2) = (s1, s2);
    if d1 == 1 {
        s1 = if s2 == 1 { d2 as isize } else { 1 };
    }
    if d2 == 1 {
        s2 = if s1 == 1 { d1 as isize } else { 1 };
    }
    let c_like = s2 == 1 && (d1 <= 1 || s1 >= d2 as isize);
    let f_like = s1 == 1 && (d2 <= 1 || s2 >= d1 as isize);
    (c_like || f_like).then_some((s1, s2))
}

/// Extents and strides of an array of `shape` and `strides` read as
/// `(group0, group1, group2)` in place, when each group merges into one stride
/// (see [`merge_group`]) and, if `blas`, the trailing two dimensions form a
/// matrix BLAS accepts (see [`blas_matrix`]).
fn merged_layout(
    shape: &[usize],
    strides: &[isize],
    groups: [&[usize]; 3],
    blas: bool,
) -> Option<([usize; 3], [isize; 3])> {
    let (n0, s0) = merge_group(shape, strides, groups[0])?;
    let (n1, s1) = merge_group(shape, strides, groups[1])?;
    let (n2, s2) = merge_group(shape, strides, groups[2])?;
    let (s1, s2) = if blas {
        blas_matrix(n1, s1, n2, s2)?
    } else {
        (s1, s2)
    };
    Some(([n0, n1, n2], [s0, s1, s2]))
}

/// Whether an array of `shape` and `strides` is one contiguous run in its axis
/// order, which is what [`einsum_dyn_into`] asks of its output.
pub(crate) fn is_contiguous(shape: &[usize], strides: &[isize]) -> bool {
    let axes: Vec<usize> = (0..shape.len()).collect();
    merge_group(shape, strides, &axes).is_some_and(|(_, inner)| inner == 1)
}

/// Elements the engine copies to make the operands of `s` readable: the
/// gathers of [`operand3`] and of [`batched_dot_into`], both operands' live at
/// once. Operands are `(shape, strides)`; the branches are those of
/// [`contract_core`].
pub(crate) fn gathered_elems(
    s: &Spec,
    left: (&[usize], &[isize]),
    right: (&[usize], &[isize]),
) -> usize {
    let extent = |shape: &[usize], axes: &[usize]| axes.iter().map(|&a| shape[a]).product();
    let nb: usize = extent(left.0, &s.left_batch);
    let k: usize = extent(left.0, &s.left_contr);
    let lf: usize = extent(left.0, &s.left_free);
    let rf: usize = extent(right.0, &s.right_free);
    let dot = lf == 1 && rf == 1 && nb > 1 && k != 1;
    let blas = k != 1 && !dot;
    let mut copied = 0;
    // The (batch, contracted) strides of each operand once it is readable; a
    // gathered copy is (batch, k) in standard layout.
    let mut sides = [(k as isize, 1isize); 2];
    let groups = [
        (
            left,
            [&s.left_batch[..], &s.left_free[..], &s.left_contr[..]],
            2,
        ),
        (
            right,
            [&s.right_batch[..], &s.right_contr[..], &s.right_free[..]],
            1,
        ),
    ];
    for (side, ((shape, strides), g, k_at)) in sides.iter_mut().zip(groups) {
        match merged_layout(shape, strides, g, blas) {
            Some((_, st)) => *side = (st[0], st[k_at]),
            None => copied += shape.iter().product::<usize>(),
        }
    }
    if dot && !dot_adds_batch_rows((nb, k), sides[0], sides[1]) {
        copied += sides.iter().filter(|side| side.1 != 1).count() * nb * k;
    }
    copied
}

/// `op` as a `(group0, group1, group2)` view without copying, when its layout
/// allows it ([`merged_layout`]).
fn strided_view3<'a>(
    op: &ArrayViewD<'a, f64>,
    g0: &[usize],
    g1: &[usize],
    g2: &[usize],
    blas: bool,
) -> Option<ArrayView3<'a, f64>> {
    use ndarray::ShapeBuilder;
    let ([n0, n1, n2], [s0, s1, s2]) = merged_layout(op.shape(), op.strides(), [g0, g1, g2], blas)?;
    // SAFETY: every axis of `op` is walked by at most the merged groups above,
    // each of which spans exactly the memory its axes span in `op` (strides
    // are positive, so `op.as_ptr()` is the lowest address and the largest
    // reachable offset, sum of (extent-1)*stride per group, is within the
    // original view's own reach); extent-1 groups are only ever indexed at 0.
    // The result borrows for `'a` like `op`, and is read-only.
    Some(unsafe {
        ArrayView3::from_shape_ptr(
            (n0, n1, n2).strides((s0 as usize, s1 as usize, s2 as usize)),
            op.as_ptr(),
        )
    })
}

/// Permute `op` to (group0, group1, group2) axis order as a 3D operand:
/// a borrowed strided view when the groups merge ([`strided_view3`]: no copy,
/// whatever the group order, so a swap of two groups, a batch axis moved
/// outermost, or any other contiguous-run layout is read in place),
/// otherwise a gathered contiguous copy (logged at debug level). `blas`
/// asks that the matrix dimensions also be BLAS-readable (set when a GEMM
/// will consume the view).
fn operand3<'a>(
    op: ArrayViewD<'a, f64>,
    g0: &[usize],
    g1: &[usize],
    g2: &[usize],
    blas: bool,
    which: &str,
) -> Operand3<'a> {
    if let Some(v) = strided_view3(&op, g0, g1, g2, blas) {
        return Operand3::Borrowed(v);
    }
    let order: Vec<usize> = g0.iter().chain(g1).chain(g2).copied().collect();
    log::debug!(
        "einsum: {which} operand permuted to {:?} (transpose copy)",
        order
    );
    let (n0, n1, n2) = (
        group_extent(&op, g0),
        group_extent(&op, g1),
        group_extent(&op, g2),
    );
    let owned = permute_to_owned(op.permuted_axes(order).view())
        .into_shape_with_order(ndarray::Ix3(n0, n1, n2))
        .expect("einsum: 3D reshape after permutation");
    Operand3::Owned(owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array, IxDyn};

    fn naive_matmul(a: &Array<f64, IxDyn>, b: &Array<f64, IxDyn>) -> Array<f64, IxDyn> {
        let (ni, nk) = (a.shape()[0], a.shape()[1]);
        let nj = b.shape()[1];
        let mut c = Array::zeros(IxDyn(&[ni, nj]));
        for i in 0..ni {
            for j in 0..nj {
                let mut s = 0.0;
                for k in 0..nk {
                    s += a[[i, k]] * b[[k, j]];
                }
                c[[i, j]] = s;
            }
        }
        c
    }

    /// `gemm_kblocked` blocks the contraction axis, which is coarse pairwise
    /// summation and therefore MORE accurate than one full-k GEMM — the reason
    /// it was chosen. This pins that claim against a Neumaier-compensated
    /// reference so a future "simplification" back to a single
    /// `general_mat_mul` cannot silently give up the accuracy.
    ///
    /// Uses a large k (that is where accumulation error lives) and operands of
    /// mixed magnitude, which is what makes summation order matter at all —
    /// uniformly-scaled random data barely distinguishes the orderings.
    #[test]
    fn kblocked_gemm_is_at_least_as_accurate_as_full_k() {
        use ndarray::Array2;

        let (m, k, n) = (24usize, 3000usize, 24usize);
        let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        // Mixed magnitudes: a few large terms among many small ones is the
        // classic case where naive left-to-right accumulation loses digits.
        let a = Array2::from_shape_fn((m, k), |(_, p)| {
            let v = rnd();
            if p % 97 == 0 {
                v * 1e6
            } else {
                v
            }
        });
        let b = Array2::from_shape_fn((k, n), |(p, _)| {
            let v = rnd();
            if p % 89 == 0 {
                v * 1e6
            } else {
                v
            }
        });

        // Neumaier-compensated reference.
        let bt = b.t().as_standard_layout().into_owned();
        let mut want = Array2::<f64>::zeros((m, n));
        for i in 0..m {
            for j in 0..n {
                let (mut sum, mut c) = (0.0f64, 0.0f64);
                for p in 0..k {
                    let prod = a[[i, p]] * bt[[j, p]];
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        c += (sum - t) + prod;
                    } else {
                        c += (prod - t) + sum;
                    }
                    sum = t;
                }
                want[[i, j]] = sum + c;
            }
        }

        let err_of = |got: &Array2<f64>| -> f64 {
            got.iter()
                .zip(want.iter())
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f64, f64::max)
        };

        let mut full = Array2::<f64>::zeros((m, n));
        general_mat_mul(1.0, &a.view(), &b.view(), 0.0, &mut full.view_mut());

        let mut blocked = Array2::<f64>::zeros((m, n));
        gemm_kblocked(&a.view(), &b.view(), &mut blocked.view_mut());

        let (e_full, e_blk) = (err_of(&full), err_of(&blocked));
        // Measured margin on this data is 1.167x (blocked 3.66e-4 vs full-k
        // 4.27e-4). Require a real improvement, not merely "no worse": a
        // >=1.05x floor still fails immediately if the blocking is removed
        // (which lands at ratio 1.000), while leaving headroom for BLAS
        // version differences. A "<= full * 1.05" style bound would NOT catch
        // that regression -- verified by mutation.
        let ratio = e_full / e_blk.max(1e-300);
        assert!(
            ratio >= 1.05,
            "k-blocked GEMM must be measurably MORE accurate than full-k \
             (blocked {e_blk:.3e} vs full-k {e_full:.3e}, ratio {ratio:.3} \
             < 1.05); if this fails, the k-blocking that justifies \
             gemm_kblocked's existence has been lost",
        );
        // And it must still be a correct product, not merely a precise one.
        assert!(
            e_blk / want.iter().fold(0.0f64, |m, w| m.max(w.abs())) < 1e-13,
            "k-blocked GEMM relative error {e_blk:.3e} is too large to be a \
             correct product",
        );
    }

    /// Deterministic mixed-magnitude test matrices. Mixed magnitudes matter:
    /// uniformly-scaled data can mask an ordering change because the low bits
    /// happen to agree, so a bit-identity test on it is weaker than it looks.
    fn gemm_pair(
        m: usize,
        k: usize,
        n: usize,
        seed: u64,
    ) -> (ndarray::Array2<f64>, ndarray::Array2<f64>) {
        use ndarray::Array2;
        let mut s = seed | 1;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let a = Array2::from_shape_fn((m, k), |(_, p)| {
            let v = rnd();
            if p % 37 == 0 {
                v * 1e7
            } else {
                v
            }
        });
        let b = Array2::from_shape_fn((k, n), |(p, _)| {
            let v = rnd();
            if p % 23 == 0 {
                v * 1e7
            } else {
                v
            }
        });
        (a, b)
    }

    /// Shapes exercised by both bit-identity tests. Deliberately covers:
    /// tall / wide / square; `m` smaller than any plausible worker count;
    /// `m` NOT divisible by the band width (short last band); `k` both above
    /// and below `GEMM_K_BLOCK`; and the 1-row / 1-col degenerate cases.
    fn banding_shape_cases() -> Vec<(usize, usize, usize, &'static str)> {
        vec![
            (1, 1, 1, "1x1x1 scalar-ish"),
            (1, 4000, 1, "single element, k >> block"),
            (1, 4000, 300, "one row (m < band)"),
            (300, 4000, 1, "one col"),
            (3, 4000, 300, "m smaller than worker count"),
            (33, 4000, 200, "m = band+1 (1-row tail must be merged)"),
            (65, 3000, 200, "m = 2*band+1 (1-row tail must be merged)"),
            (34, 4000, 200, "m = band+2 (smallest legal 2-row tail)"),
            (64, 4000, 64, "m divisible by band"),
            (200, 100, 200, "k BELOW GEMM_K_BLOCK"),
            (200, 128, 200, "k EXACTLY GEMM_K_BLOCK"),
            (200, 129, 200, "k one past GEMM_K_BLOCK"),
            (301, 1000, 97, "tall, non-divisible m, prime-ish n"),
            (97, 3000, 401, "wide"),
            (256, 2048, 256, "square, all powers of two"),
        ]
    }

    /// `row_band_bounds` must (a) exactly partition `0..m` in ascending order
    /// and (b) NEVER emit a 1-row band, for every `m` and every even width.
    #[test]
    fn row_band_bounds_partition_and_never_one_row() {
        for width in [2usize, 4, 32, 64, 256] {
            for m in 0..600usize {
                let b = row_band_bounds(m, width);
                // (a) exact ascending partition of 0..m.
                let mut expect = 0usize;
                for &(r0, r1) in &b {
                    assert_eq!(
                        r0, expect,
                        "m={m} w={width}: band starts {r0}, want {expect}"
                    );
                    assert!(r1 > r0, "m={m} w={width}: empty band {r0}..{r1}");
                    expect = r1;
                }
                assert_eq!(expect, m, "m={m} w={width}: cover 0..{expect}, not 0..{m}");
                // (b) no 1-row band (m==1 aside: the whole product is one row,
                // and the serial path handles it).
                if m > 1 {
                    for &(r0, r1) in &b {
                        assert!(
                            r1 - r0 >= 2,
                            "m={m} w={width}: band {r0}..{r1} is 1 row wide",
                        );
                    }
                }
            }
        }
    }

    /// `row_band_width` must ALWAYS return an even width — that is the
    /// bit-identity invariant (`is_valid_band_width`), and it must hold for
    /// every `m` and every worker count, including the ones that hit the
    /// clamp boundaries.
    #[test]
    fn row_band_width_is_always_even() {
        for workers in [1usize, 2, 3, 4, 6, 8, 12, 16, 64, 128] {
            for m in 0..2000usize {
                let w = row_band_width(m, workers);
                assert!(
                    is_valid_band_width(w),
                    "m={m} workers={workers}: band width {w} is ODD — OpenBLAS's \
                     dgemm m-unroll of 2 makes odd bands non-bit-identical",
                );
                assert!(
                    (GEMM_ROW_BAND_MIN..=GEMM_ROW_BAND_MAX + 1).contains(&w),
                    "m={m} workers={workers}: band width {w} out of clamp range",
                );
            }
        }
    }

    /// THE load-bearing invariant: **every EVEN band width is bit-identical to
    /// the unbanded product, and odd widths are not.** This is what licenses
    /// `row_band_width` to depend on the worker count — the width becomes a
    /// pure PERFORMANCE knob that cannot move the answer.
    ///
    /// (Contrast `ferric_scf::reduce`, where band width changes the fold ORDER
    /// and so MUST be shape-pure. A row band accumulates nothing across bands,
    /// so there is no order to change — only OpenBLAS's internal m-unroll of 2
    /// matters, hence the parity rule.)
    ///
    /// This sweeps EVERY width `1..=m`, not a sample. An earlier version
    /// checked only powers of two, which all pass, and wrongly concluded that
    /// any width >= 2 was safe; width 3 differs on 7809/29197 elements. Do not
    /// narrow this back to a sample.
    ///
    /// It also asserts the two claims are each REACHABLE — that at least one
    /// odd width actually differed, and that the production `row_band_bounds`
    /// merged-tail case (which makes the last band odd) was actually
    /// exercised. A pass condition that never fires is arithmetic, not
    /// measurement.
    #[test]
    fn every_even_band_width_is_bit_identical() {
        use ndarray::Array2;

        fn banded_at(
            width: usize,
            left: &ndarray::ArrayView2<f64>,
            right: &ndarray::ArrayView2<f64>,
            out: &mut ndarray::ArrayViewMut2<f64>,
        ) {
            let m = left.nrows();
            let mut r0 = 0;
            while r0 < m {
                let mut r1 = (r0 + width).min(m);
                if m - r1 == 1 && width > 1 {
                    r1 = m;
                }
                let lb = left.slice(ndarray::s![r0..r1, ..]);
                let mut ob = out.slice_mut(ndarray::s![r0..r1, ..]);
                gemm_kblocked(&lb, right, &mut ob);
                r0 = r1;
            }
        }

        for (m, k, n) in [
            (301usize, 1000usize, 97usize),
            (128, 2000, 64),
            (65, 3000, 33),
        ] {
            let (a, b) = gemm_pair(m, k, n, 0xb17_1de4 ^ m as u64);
            let mut want = Array2::<f64>::zeros((m, n));
            gemm_kblocked(&a.view(), &b.view(), &mut want.view_mut());

            // (1) Exhaustive parity map over every width.
            let mut odd_that_differed = 0usize;
            for width in 1..=m {
                let mut got = Array2::<f64>::zeros((m, n));
                banded_at(width, &a.view(), &b.view(), &mut got.view_mut());
                let bad = got
                    .iter()
                    .zip(want.iter())
                    .filter(|(g, w)| g.to_bits() != w.to_bits())
                    .count();
                if width % 2 == 0 {
                    assert_eq!(
                        bad,
                        0,
                        "({m}x{k}x{n}) EVEN band width {width}: {bad}/{} elements differ \
                         from the unbanded product. Even-width bit-identity is the \
                         invariant that lets the band width depend on thread count; if \
                         it fails, gemm_row_banded is unsound and must be reverted.",
                        m * n,
                    );
                } else if bad > 0 {
                    odd_that_differed += 1;
                }
            }
            // Reachability: the odd-width failure mode must be real, or the
            // parity rule is guarding against nothing.
            assert!(
                odd_that_differed > 0,
                "({m}x{k}x{n}) NO odd band width differed from the unbanded product. \
                 The OpenBLAS m-unroll-of-2 effect that is_valid_band_width guards \
                 against appears to be gone — re-measure before trusting the parity rule.",
            );

            // (2) The PRODUCTION bounds, whose 1-row-tail merge deliberately
            // makes the final band ODD (width+1). That band is a merged tail,
            // not an independently-dispatched odd band, so it must still be
            // bit-identical. Measured, not argued.
            let mut merged_cases = 0usize;
            for width in (2..=m.min(64)).step_by(2) {
                let bounds = row_band_bounds(m, width);
                if bounds.iter().any(|&(r0, r1)| (r1 - r0) % 2 == 1) {
                    merged_cases += 1;
                }
                let mut got = Array2::<f64>::zeros((m, n));
                for &(r0, r1) in &bounds {
                    let lb = a.slice(ndarray::s![r0..r1, ..]);
                    let mut ob = got.slice_mut(ndarray::s![r0..r1, ..]);
                    gemm_kblocked(&lb, &b.view(), &mut ob);
                }
                let bad = got
                    .iter()
                    .zip(want.iter())
                    .filter(|(g, w)| g.to_bits() != w.to_bits())
                    .count();
                assert_eq!(
                    bad,
                    0,
                    "({m}x{k}x{n}) production row_band_bounds at width {width}: \
                     {bad}/{} elements differ",
                    m * n,
                );
            }
            println!(
                "({m}x{k}x{n}): even-width identity OK; {odd_that_differed} odd widths \
                 differed; {merged_cases} production widths had an odd merged tail band"
            );
        }
    }

    /// Width sweep (`--ignored`): for each shape, time the serial product and
    /// then an explicitly-banded product at a range of FIXED band widths, so
    /// the width/parallelism tradeoff is measured rather than guessed.
    #[test]
    #[ignore]
    fn gemm_band_width_sweep() {
        use ndarray::Array2;
        use rayon::prelude::*;
        use std::time::Instant;

        // Band at an explicit width, bypassing row_band_width. Same 1-row-tail
        // merge rule so every point in the sweep is bit-identical.
        fn banded_at(
            width: usize,
            left: &ndarray::ArrayView2<f64>,
            right: &ndarray::ArrayView2<f64>,
            out: &mut ndarray::ArrayViewMut2<f64>,
        ) {
            let m = left.nrows();
            let mut bounds = Vec::new();
            let mut r0 = 0;
            while r0 < m {
                let mut r1 = (r0 + width).min(m);
                if m - r1 == 1 {
                    r1 = m;
                }
                bounds.push((r0, r1));
                r0 = r1;
            }
            let mut bands: Vec<ndarray::ArrayViewMut2<f64>> = Vec::with_capacity(bounds.len());
            let mut rest = out.view_mut();
            for &(a, b) in &bounds {
                let (h, t) = rest.split_at(ndarray::Axis(0), b - a);
                bands.push(h);
                rest = t;
            }
            with_blas_threads(1, || {
                bands
                    .par_iter_mut()
                    .zip(bounds.par_iter())
                    .for_each(|(band, &(a, b))| {
                        let lb = left.slice(ndarray::s![a..b, ..]);
                        gemm_kblocked(&lb, right, band);
                    });
            });
        }

        let shapes: Vec<(usize, usize, usize, &str)> = vec![
            (100, 600, 100, "no=nv=10 naux=600"),
            (400, 600, 400, "no=10 nv=40 naux=600"),
            (1600, 1200, 1600, "CCSD ovov-ish"),
            (2500, 2500, 2500, "square 2500"),
            (100, 20000, 100, "k-dominated"),
            (5000, 300, 300, "very tall small k"),
            // Closed-shell CCSD (2026-12-05): propane/cc-pVDZ (no 13, nv 69)
            // ring/Wvoov `ldkc,ilda->kcia`, pp ladder, ladder Y term; butane
            // (no 17, nv 89) ring.
            (897, 897, 897, "CCSD ring propane"),
            (4761, 4761, 169, "CCSD pp ladder propane"),
            (897, 4761, 169, "CCSD ladder Y propane"),
            (1513, 1513, 1513, "CCSD ring butane"),
        ];
        let widths = [16usize, 32, 38, 64, 76, 128, 150, 200, 256, 512, 1024];
        println!("rayon threads = {}", rayon::current_num_threads());
        print!("{:<34} {:>9}", "shape", "serial");
        for w in widths {
            print!(" {:>8}", format!("w{w}"));
        }
        println!("   (speedup vs serial)");
        for (m, k, n, label) in shapes {
            let (a, b) = gemm_pair(m, k, n, 0x5eed ^ m as u64);
            let mut o = Array2::<f64>::zeros((m, n));
            let reps = if 2 * m * n * k > 2_000_000_000 { 2 } else { 5 };

            gemm_kblocked(&a.view(), &b.view(), &mut o.view_mut());
            let t = Instant::now();
            for _ in 0..reps {
                gemm_kblocked(&a.view(), &b.view(), &mut o.view_mut());
            }
            let ser = t.elapsed().as_secs_f64() / reps as f64;

            print!(
                "{:<34} {:>8.2}m",
                format!("{label} [{m}x{k}x{n}]"),
                ser * 1e3
            );
            for w in widths {
                banded_at(w, &a.view(), &b.view(), &mut o.view_mut());
                let t = Instant::now();
                for _ in 0..reps {
                    banded_at(w, &a.view(), &b.view(), &mut o.view_mut());
                }
                let el = t.elapsed().as_secs_f64() / reps as f64;
                print!(" {:>7.2}x", ser / el);
            }
            println!();
        }
    }

    /// Microbenchmark (`--ignored`), not a regression test: serial
    /// `gemm_kblocked` vs `gemm_row_banded` at CCSD-representative shapes.
    /// Run with `--test-threads=1` and `OPENBLAS_NUM_THREADS=1`.
    #[test]
    #[ignore]
    fn gemm_banding_bench() {
        use ndarray::Array2;
        use std::time::Instant;

        let shapes: Vec<(usize, usize, usize, &str)> = vec![
            (100, 600, 100, "Pia,Pjb->iajb  no=nv=10, naux=600"),
            (400, 600, 400, "Pia,Pjb->iajb  no=10 nv=40, naux=600"),
            (1600, 1200, 1600, "CCSD ovov-ish  no=10 nv=40"),
            (2500, 2500, 2500, "square 2500 (VVVV-ish slab)"),
            (100, 20000, 100, "k-dominated: thin bands"),
            (40, 20000, 40, "k-dominated, tiny m"),
            (64, 4000, 4000, "small m, wide n"),
            (5000, 300, 300, "very tall, small k"),
        ];
        let threads = rayon::current_num_threads();
        println!("rayon threads = {threads}");
        println!(
            "{:<38} {:>10} {:>10} {:>8}",
            "shape", "serial ms", "band ms", "speedup"
        );
        for (m, k, n, label) in shapes {
            let (a, b) = gemm_pair(m, k, n, 0x5eed ^ m as u64);
            let mut o = Array2::<f64>::zeros((m, n));

            // Warm up + time serial.
            gemm_kblocked(&a.view(), &b.view(), &mut o.view_mut());
            let reps = if 2 * m * n * k > 2_000_000_000 { 2 } else { 5 };
            let t = Instant::now();
            for _ in 0..reps {
                gemm_kblocked(&a.view(), &b.view(), &mut o.view_mut());
            }
            let ser = t.elapsed().as_secs_f64() / reps as f64;

            gemm_row_banded(&a.view(), &b.view(), &mut o.view_mut());
            let t = Instant::now();
            for _ in 0..reps {
                gemm_row_banded(&a.view(), &b.view(), &mut o.view_mut());
            }
            let ban = t.elapsed().as_secs_f64() / reps as f64;

            println!(
                "{:<38} {:>10.2} {:>10.2} {:>7.2}x",
                format!("{label} [{m}x{k}x{n}]"),
                ser * 1e3,
                ban * 1e3,
                ser / ban
            );
        }
    }

    /// Serial GEMM time and accuracy against the contraction-axis block width
    /// (`--ignored`, `--nocapture`, `--test-threads=1`, `OPENBLAS_NUM_THREADS=1`).
    /// Accuracy is the max |error| against a Neumaier-compensated reference on
    /// a few sampled elements.
    #[test]
    #[ignore]
    fn gemm_k_block_sweep() {
        use ndarray::Array2;
        use std::time::Instant;
        let shapes = [
            (2000usize, 300usize, 2000usize),
            (2000, 2000, 2000),
            (400, 10000, 2000),
            (100, 8000, 100),
        ];
        let blocks = [128usize, 256, 512, 1024, 2048, 4096, usize::MAX];
        for (m, k, n) in shapes {
            let (a, b) = gemm_pair(m, k, n, 7);
            // Compensated reference on 40 sampled elements.
            let mut samples = Vec::new();
            for t in 0..40 {
                let (i, j) = ((t * 7919) % m, (t * 104729) % n);
                let (mut s, mut c) = (0.0f64, 0.0f64);
                for p in 0..k {
                    let y = a[[i, p]] * b[[p, j]];
                    let tt = s + y;
                    c += if s.abs() >= y.abs() {
                        (s - tt) + y
                    } else {
                        (y - tt) + s
                    };
                    s = tt;
                }
                samples.push((i, j, s + c));
            }
            for &blk in &blocks {
                let mut o = Array2::<f64>::zeros((m, n));
                gemm_blocked(1.0, &a.view(), &b.view(), 0.0, &mut o.view_mut(), blk);
                let t = Instant::now();
                let reps = 3;
                for _ in 0..reps {
                    gemm_blocked(1.0, &a.view(), &b.view(), 0.0, &mut o.view_mut(), blk);
                }
                let dt = t.elapsed().as_secs_f64() / reps as f64;
                let err = samples
                    .iter()
                    .map(|&(i, j, r)| (o[[i, j]] - r).abs())
                    .fold(0.0, f64::max);
                println!(
                    "{m}x{k}x{n} block {:>8}: {:8.1} ms  {:6.1} GFLOP/s  maxerr {:.2e}",
                    if blk == usize::MAX {
                        "full".to_string()
                    } else {
                        blk.to_string()
                    },
                    dt * 1e3,
                    2.0 * (m * n * k) as f64 / dt / 1e9,
                    err
                );
            }
        }
    }

    /// TEMPORARY diagnostic probe (`--ignored`), not a regression test.
    #[test]
    #[ignore]
    fn rowsplit_probe() {
        use ndarray::Array2;
        for (m, k, n) in [
            (33usize, 4000usize, 200usize),
            (64, 4000, 64),
            (301, 1000, 97),
        ] {
            println!("--- m={m} k={k} n={n} ---");
            let (a, b) = gemm_pair(m, k, n, 0xfeed);
            let mut full = Array2::<f64>::zeros((m, n));
            general_mat_mul(1.0, &a.view(), &b.view(), 0.0, &mut full.view_mut());
            for split in [64usize, 32, 16, 8, 4, 2, 1] {
                let mut got = Array2::<f64>::zeros((m, n));
                let mut r0 = 0;
                while r0 < m {
                    // MERGE a would-be 1-row remainder into the previous band:
                    // if the tail after this band would be a single row, take
                    // it now. Tests the "only m=1 differs" hypothesis.
                    let mut r1 = (r0 + split).min(m);
                    if m - r1 == 1 && split > 1 {
                        r1 = m;
                    }
                    let la = a.slice(ndarray::s![r0..r1, ..]);
                    let mut ob = got.slice_mut(ndarray::s![r0..r1, ..]);
                    general_mat_mul(1.0, &la, &b.view(), 0.0, &mut ob);
                    r0 = r1;
                }
                let bad = got
                    .iter()
                    .zip(full.iter())
                    .filter(|(g, w)| g.to_bits() != w.to_bits())
                    .count();
                let rows: Vec<usize> = (0..m)
                    .filter(|&i| (0..n).any(|j| got[[i, j]].to_bits() != full[[i, j]].to_bits()))
                    .collect();
                let maxdev = got
                    .iter()
                    .zip(full.iter())
                    .map(|(g, w)| (g - w).abs())
                    .fold(0.0f64, f64::max);
                let shown: Vec<usize> = rows.iter().copied().take(12).collect();
                println!(
                    "split={split}: {bad}/{} differ (maxdev {maxdev:.3e}); {} rows differ, first {shown:?}",
                    m * n,
                    rows.len()
                );
            }
        }
    }

    /// EXACTNESS ANCHOR for the row-banded GEMM.
    ///
    /// `gemm_row_banded` must reproduce the serial `gemm_kblocked` product
    /// BIT-FOR-BIT (`to_bits()` equality, not an epsilon bound). This is the
    /// whole justification for turning banding on by default rather than
    /// leaving it opt-in like the OpenBLAS m/n threading: banding cannot change
    /// any element's k-summation order, because each band is the same
    /// ascending-k block loop restricted to a disjoint row slab.
    ///
    /// If this ever fails, the banded path is NOT a free win and must go back
    /// behind an opt-in flag.
    #[test]
    fn row_banded_gemm_is_bit_identical_to_serial() {
        use ndarray::Array2;
        for (m, k, n, label) in banding_shape_cases() {
            let (a, b) = gemm_pair(m, k, n, 0xfeed_beef ^ (m as u64) << 20 ^ (k as u64));

            let mut want = Array2::<f64>::zeros((m, n));
            gemm_kblocked(&a.view(), &b.view(), &mut want.view_mut());

            let mut got = Array2::<f64>::zeros((m, n));
            gemm_row_banded(&a.view(), &b.view(), &mut got.view_mut());

            let bad = got
                .iter()
                .zip(want.iter())
                .filter(|(g, w)| g.to_bits() != w.to_bits())
                .count();
            assert_eq!(
                bad,
                0,
                "{label} ({m}x{k}x{n}): row-banded GEMM must be BIT-identical to \
                 serial gemm_kblocked, but {bad}/{} elements differ",
                m * n,
            );
        }
    }

    /// The banded result must not depend on the worker count.
    ///
    /// Here the band WIDTH really does vary with the worker count (see
    /// `row_band_width`) — unusually for this codebase, that is deliberate and
    /// safe, because every even width is bit-identical
    /// (`every_even_band_width_is_bit_identical`). This test is what holds that
    /// license to account: it runs the exact bounds each worker count would
    /// produce and requires one identical bit pattern across all of them.
    ///
    /// It deliberately does NOT go through `pool.install(gemm_row_banded)`:
    /// that would take the `current_thread_index().is_some()` serial fallback
    /// and pass vacuously no matter how broken the banding was. Instead it
    /// drives `row_band_width`/`row_band_bounds` for each simulated worker
    /// count directly, which is the code path whose thread-dependence is at
    /// issue. (`row_banded_gemm_is_bit_identical_to_serial` covers the real
    /// parallel entry point, outside any pool.)
    #[test]
    fn row_banded_gemm_is_thread_count_independent() {
        use ndarray::Array2;
        for (m, k, n, label) in banding_shape_cases() {
            let (a, b) = gemm_pair(m, k, n, 0x1234_5678 ^ (n as u64) << 16 ^ (k as u64));

            // Reference: the unbanded serial product.
            let mut want = Array2::<f64>::zeros((m, n));
            gemm_kblocked(&a.view(), &b.view(), &mut want.view_mut());

            // For each worker count, run the bands that count would produce.
            let mut widths = Vec::new();
            for threads in [1usize, 2, 3, 4, 6, 8, 12, 16, 64] {
                let width = row_band_width(m, threads);
                widths.push(width);
                let mut got = Array2::<f64>::zeros((m, n));
                for &(r0, r1) in &row_band_bounds(m, width) {
                    let lb = a.slice(ndarray::s![r0..r1, ..]);
                    let mut ob = got.slice_mut(ndarray::s![r0..r1, ..]);
                    gemm_kblocked(&lb, &b.view(), &mut ob);
                }
                let bad = got
                    .iter()
                    .zip(want.iter())
                    .filter(|(g, w)| g.to_bits() != w.to_bits())
                    .count();
                assert_eq!(
                    bad,
                    0,
                    "{label} ({m}x{k}x{n}): the bands chosen for {threads} workers \
                     (width {width}) differ from the unbanded product in {bad}/{} \
                     elements — the band width may vary with thread count ONLY \
                     because every even width is bit-identical",
                    m * n,
                );
            }
            // Reachability: on at least some shape the worker count must
            // actually CHANGE the width, or this test proves nothing about
            // thread-dependence.
            widths.dedup();
            if m >= 4 * GEMM_ROW_BAND_MIN {
                assert!(
                    widths.len() > 1,
                    "{label} ({m}x{k}x{n}): row_band_width returned the same width for \
                     every worker count, so this test never exercised a varying split",
                );
            }

            // And the real entry point, outside any pool, still matches.
            let mut ambient = Array2::<f64>::zeros((m, n));
            gemm_row_banded(&a.view(), &b.view(), &mut ambient.view_mut());
            let bad = ambient
                .iter()
                .zip(want.iter())
                .filter(|(g, w)| g.to_bits() != w.to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "{label} ({m}x{k}x{n}): gemm_row_banded differs in {bad} elements"
            );
        }
    }

    /// End-to-end: the public `einsum_binary` entry point (which now routes
    /// through `gemm_row_banded`) is bit-identical at 1 / 4 / 12 rayon threads
    /// on a contraction large enough to actually band.
    #[test]
    fn einsum_binary_is_thread_count_independent() {
        // Pia,Pjb->iajb with P=600, i=a=j=b=10 -> m=n=100, k=600. 2*100*100*600
        // = 12 MFLOP, above PAR_GEMM_MIN_FLOPS.
        let (np, ni) = (600usize, 10usize);
        let mut s: u64 = 0xdead_c0de;
        let v: Vec<f64> = (0..np * ni * ni)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let bt = Array::from_shape_vec(IxDyn(&[np, ni, ni]), v).unwrap();

        let run = || {
            einsum_binary(
                bt.view(),
                &[1, 2],
                &[0],
                bt.view(),
                &[1, 2],
                &[0],
                &[ni, ni, ni, ni],
            )
            .unwrap()
        };
        let ambient = run();
        for threads in [1usize, 4, 12] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(run);
            let bad = got
                .iter()
                .zip(ambient.iter())
                .filter(|(g, w)| g.to_bits() != w.to_bits())
                .count();
            assert_eq!(
                bad,
                0,
                "einsum_binary at {threads} rayon threads differs from ambient in \
                 {bad}/{} elements",
                ambient.len(),
            );
        }
    }

    /// `permute_to_owned` fans the transpose gather out over rayon above
    /// `PAR_PERMUTE_MIN_ELEMS`. It must produce EXACTLY what the serial
    /// `as_standard_layout().into_owned()` produces — this is pure data
    /// movement (every output element written once, by one worker), so unlike
    /// a reduction it is bit-identical, not merely close.
    ///
    /// Shapes deliberately straddle the threshold and include a non-divisible
    /// leading extent (so the last rayon chunk is short) and a leading extent
    /// of 1 (which takes the serial short-circuit).
    /// `to_2d_or_transpose` lets `general_mat_mul` absorb a group-swap into
    /// dgemm's transa/transb flag instead of materializing a permuted copy. A
    /// wrong transpose here does not crash — it silently computes a DIFFERENT
    /// contraction — so this checks the engine against a brute-force
    /// index-by-index reference over real workspace specs.
    ///
    /// The specs are chosen to cover all three dispatch cases: an operand
    /// already contiguous (`Pia,Pjb->iajb` left), an operand reachable by pure
    /// transpose (`ijcd,abcd->ijab` right — the O(N^6) CCSD VVVV term), and a
    /// genuinely interleaved one that must still copy (`akic,kjbc->aijb`).
    /// Extents are deliberately distinct primes so a transposed-but-wrong
    /// result cannot accidentally match by symmetry.
    #[test]
    fn transpose_dispatch_matches_naive_reference() {
        // (spec, dims) with every index a distinct extent.
        let dims: std::collections::HashMap<char, usize> = [
            ('P', 7),
            ('i', 3),
            ('j', 4),
            ('a', 5),
            ('b', 2),
            ('c', 6),
            ('d', 3),
            ('k', 2),
            ('l', 4),
        ]
        .into_iter()
        .collect();
        let specs = [
            "Pia,Pjb->iajb",
            "ijcd,abcd->ijab",
            "akic,kjbc->aijb",
            "ijcd,klcd->ijkl",
        ];

        for spec in specs {
            let (lhs, out) = spec.split_once("->").unwrap();
            let (ls, rs) = lhs.split_once(',').unwrap();
            let (ls, rs, out) = (ls.as_bytes(), rs.as_bytes(), out.as_bytes());
            let ext = |s: &[u8]| -> Vec<usize> { s.iter().map(|c| dims[&(*c as char)]).collect() };
            let (lsh, rsh, osh) = (ext(ls), ext(rs), ext(out));

            let mk = |shape: &[usize], seed: u64| {
                let n: usize = shape.iter().product();
                let mut s = seed;
                let v: Vec<f64> = (0..n)
                    .map(|_| {
                        s = s
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                    })
                    .collect();
                Array::from_shape_vec(IxDyn(shape), v).unwrap()
            };
            let l = mk(&lsh, 0xabcd);
            let r = mk(&rsh, 0x1234);

            // Axis roles, exactly as the macro computes them.
            let contr: Vec<u8> = ls
                .iter()
                .copied()
                .filter(|c| rs.contains(c) && !out.contains(c))
                .collect();
            let pos = |s: &[u8], want: &[u8]| -> Vec<usize> {
                want.iter()
                    .map(|c| s.iter().position(|x| x == c).unwrap())
                    .collect()
            };
            let lfree: Vec<u8> = ls.iter().copied().filter(|c| out.contains(c)).collect();
            let rfree: Vec<u8> = rs.iter().copied().filter(|c| out.contains(c)).collect();

            let got = einsum_binary(
                l.view(),
                &pos(ls, &lfree),
                &pos(ls, &contr),
                r.view(),
                &pos(rs, &rfree),
                &pos(rs, &contr),
                &osh,
            )
            .unwrap();

            // Brute force: walk every output index and every contracted index.
            let mut want = ArrayD::<f64>::zeros(IxDyn(&osh));
            let letters: Vec<u8> = out.iter().chain(contr.iter()).copied().collect();
            let extents: Vec<usize> = letters.iter().map(|c| dims[&(*c as char)]).collect();
            let total: usize = extents.iter().product();
            for flat in 0..total {
                // Decode a mixed-radix index over (out..., contr...).
                let mut rem = flat;
                let mut idx = std::collections::HashMap::new();
                for (k, &e) in letters.iter().zip(extents.iter()).rev() {
                    idx.insert(*k, rem % e);
                    rem /= e;
                }
                let pick = |s: &[u8]| -> Vec<usize> { s.iter().map(|c| idx[c]).collect() };
                let contrib = l[IxDyn(&pick(ls))] * r[IxDyn(&pick(rs))];
                want[IxDyn(&pick(out))] += contrib;
            }

            let max_dev = got
                .iter()
                .zip(want.iter())
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_dev < 1e-12,
                "{spec}: transpose-dispatch result differs from the naive \
                 reference by {max_dev:.3e}",
            );
        }
    }

    #[test]
    fn parallel_permute_matches_serial_bitwise() {
        // (shape, permutation) pairs; several exceed PAR_PERMUTE_MIN_ELEMS.
        let cases: Vec<(Vec<usize>, Vec<usize>)> = vec![
            (vec![7, 5, 3], vec![2, 0, 1]),          // small -> serial path
            (vec![41, 13, 17, 3], vec![2, 3, 0, 1]), // large, non-divisible
            (vec![64, 32, 32], vec![1, 2, 0]),       // large, power-of-two
            (vec![1, 400, 400], vec![2, 1, 0]),      // leading extent 1
            (vec![400, 400], vec![1, 0]),            // plain 2D transpose
        ];
        for (shape, order) in cases {
            let n: usize = shape.iter().product();
            let a = Array::from_shape_vec(
                IxDyn(&shape),
                (0..n).map(|x| x as f64 * 0.5 - 3.0).collect(),
            )
            .unwrap();
            let permuted = a.view().permuted_axes(order.clone());
            let want = permuted.as_standard_layout().into_owned();
            let got = permute_to_owned(permuted.view());
            assert_eq!(
                got.shape(),
                want.shape(),
                "shape mismatch for {shape:?} / {order:?}"
            );
            assert!(
                got.iter()
                    .zip(want.iter())
                    .all(|(g, w)| g.to_bits() == w.to_bits()),
                "parallel permute must be BIT-identical to serial for {shape:?} / {order:?}",
            );
        }
    }

    #[test]
    fn matmul_contracted_last_first_no_transpose() {
        let a = Array::from_shape_vec(IxDyn(&[2, 3]), (0..6).map(|x| x as f64).collect()).unwrap();
        let b = Array::from_shape_vec(IxDyn(&[3, 2]), (0..6).map(|x| x as f64).collect()).unwrap();
        let out = einsum_binary(a.view(), &[0], &[1], b.view(), &[1], &[0], &[2, 2]).unwrap();
        let want = naive_matmul(&a, &b);
        assert!((&out - &want).iter().all(|x| x.abs() < 1e-12));
    }

    #[test]
    fn contraction_needs_transpose() {
        let a = Array::from_shape_vec(IxDyn(&[3, 2]), (0..6).map(|x| x as f64).collect()).unwrap();
        let b = Array::from_shape_vec(IxDyn(&[2, 3]), (0..6).map(|x| x as f64).collect()).unwrap();
        let out = einsum_binary(a.view(), &[1], &[0], b.view(), &[0], &[1], &[2, 2]).unwrap();
        let mut want = Array::zeros(IxDyn(&[2, 2]));
        for i in 0..2 {
            for j in 0..2 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += a[[k, i]] * b[[j, k]];
                }
                want[[i, j]] = s;
            }
        }
        assert!((&out - &want).iter().all(|x| x.abs() < 1e-12));
    }

    #[test]
    fn scalar_output() {
        let a = Array::from_shape_vec(IxDyn(&[2, 2]), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Array::from_shape_vec(IxDyn(&[2, 2]), vec![1.0, 1.0, 1.0, 1.0]).unwrap();
        let out = einsum_binary(a.view(), &[], &[0, 1], b.view(), &[], &[0, 1], &[]).unwrap();
        assert_eq!(out.len(), 1);
        assert!((out.iter().next().unwrap() - 10.0).abs() < 1e-12);
    }

    /// `permute_to_owned` must be bit-identical to ndarray's own serial
    /// `as_standard_layout().into_owned()`, at every thread count.
    ///
    /// This is the invariant the CC/MP2 antisymmetrizers rely on. They call this
    /// function rather than ndarray's serial path, and
    /// that substitution is only safe because the two produce *the same bytes*.
    /// A permutation is pure data movement — every output element is written
    /// exactly once, by one worker, with a value copied from one input element
    /// — so unlike a reduction there is no summation order to perturb, and the
    /// result cannot depend on how the outer axis is split across workers.
    ///
    /// The test pins that claim rather than trusting it: if someone ever adds
    /// accumulation to the permute path, or splits on an axis other than the
    /// outermost, this fails loudly instead of silently perturbing CCSD
    /// amplitudes. Shapes straddle `PAR_PERMUTE_MIN_ELEMS` (64K) so both the
    /// serial-fallback and the parallel branch are exercised.
    #[test]
    fn permute_to_owned_is_bit_identical_across_thread_counts() {
        // (shape, axis permutation, label) — the last two clear 64K elements
        // and so take the rayon path; the first two fall back to serial.
        let cases: &[(&[usize], &[usize], &str)] = &[
            (&[8, 8, 8, 8], &[1, 0, 3, 2], "small 4-D, below threshold"),
            (&[6, 5, 7, 4], &[3, 1, 0, 2], "ragged 4-D, below threshold"),
            (
                &[16, 16, 16, 16],
                &[1, 0, 3, 2],
                "P(ij)P(ab)-shaped, above threshold",
            ),
            (
                &[12, 14, 13, 15],
                &[2, 0, 3, 1],
                "ragged 4-D, above threshold",
            ),
        ];

        for (shape, axes, label) in cases {
            let n: usize = shape.iter().product();
            // Deterministic LCG, with occasional huge magnitudes so that any
            // accidental arithmetic (rather than pure movement) would show up.
            let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
            let src = ArrayD::from_shape_fn(IxDyn(shape), |_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                if s.is_multiple_of(41) {
                    v * 1e9
                } else {
                    v
                }
            });

            // Reference: ndarray's serial path — exactly what the call sites
            // used before this function existed.
            let want = src
                .view()
                .permuted_axes(IxDyn(axes))
                .as_standard_layout()
                .into_owned();

            for threads in [1usize, 2, 3, 4, 8, 13] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool builds");
                let got = pool.install(|| permute_to_owned(src.view().permuted_axes(IxDyn(axes))));

                assert_eq!(
                    got.shape(),
                    want.shape(),
                    "{label}: shape changed at {threads} workers"
                );
                let bad = got
                    .iter()
                    .zip(want.iter())
                    .filter(|(g, w)| g.to_bits() != w.to_bits())
                    .count();
                assert_eq!(
                    bad, 0,
                    "{label} (n={n}): {bad}/{n} elements differ from the serial \
                     reference at {threads} workers — a permutation is pure data \
                     movement and MUST be bit-identical regardless of how the \
                     outermost axis is banded across workers"
                );
            }
        }
    }

    #[test]
    fn three_index_eri_build() {
        let p = 2;
        let n = 2;
        let bt = Array::from_shape_vec(
            IxDyn(&[p, n, n]),
            (0..p * n * n).map(|x| x as f64).collect(),
        )
        .unwrap();
        let out = einsum_binary(
            bt.view(),
            &[1, 2],
            &[0],
            bt.view(),
            &[1, 2],
            &[0],
            &[n, n, n, n],
        )
        .unwrap();
        let mut want = Array::zeros(IxDyn(&[n, n, n, n]));
        for i in 0..n {
            for a in 0..n {
                for j in 0..n {
                    for b in 0..n {
                        let mut s = 0.0;
                        for pp in 0..p {
                            s += bt[[pp, i, a]] * bt[[pp, j, b]];
                        }
                        want[[i, a, j, b]] = s;
                    }
                }
            }
        }
        assert!((&out - &want).iter().all(|x| x.abs() < 1e-12));
    }
}
