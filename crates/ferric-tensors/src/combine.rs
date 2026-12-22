//! Fused element-wise combination of permuted rank-4 arrays.
//!
//! Coupled-cluster residuals are long chains like
//! `r2 = r2 + tmp + tmp.transpose(1,0,3,2)` or
//! `W = perm(a1) - perm(a2) + perm(a3) - 0.5*perm(a4) ...`, where each operand
//! is a GEMM result that first has to be permuted into the residual's axis
//! order. Written with ndarray operators, every permute is a gathered copy and
//! every `+`/`-` is a serial pass that allocates a fresh array.
//! [`combine4`] / [`combine4_into`] do the whole chain in ONE parallel pass:
//! each source is read in place through its permutation (no copy), and the
//! caller's closure evaluates the chain per element.
//!
//! **Bit-identical to the operator chain it replaces**, for any thread count:
//! the closure sees exactly the operand values the chain would, and Rust
//! evaluates `((v0 - v1) + v2) - 0.5 * v3` in the same left-to-right order as
//! `&(&(&a - &b) + &c) - &(0.5 * &d)`, with the same roundings (a product by
//! `0.5` or `2.0` is exact; an IEEE sum does not depend on where it runs).
//! There is no reduction, so no summation order can depend on the split.
//! Only the work distribution changes: disjoint output slabs over rayon.

use ndarray::{ArrayD, IxDyn};
use rayon::prelude::*;

/// Most sources one [`combine4`] call takes (a fixed array keeps the inner
/// loop allocation-free).
pub const COMBINE_MAX_SOURCES: usize = 8;

/// Below this many output elements the pass runs on the caller thread.
const PAR_MIN_ELEMS: usize = 1 << 16;

/// One operand of [`combine4`]: the C-contiguous rank-4 array `data` read
/// through the axis map `axes`, exactly as `permute(data, axes)` would present
/// it (output axis `q` walks `data`'s axis `axes[q]`), but without the copy.
#[derive(Clone, Copy)]
pub struct PermSrc<'a> {
    data: &'a [f64],
    dims: [usize; 4],
    strides: [usize; 4],
}

impl<'a> PermSrc<'a> {
    /// `x` viewed as `x.permuted_axes(axes)`. Panics unless `x` is rank 4 and
    /// C-contiguous and `axes` is a permutation of `0..4`.
    pub fn new(x: &'a ArrayD<f64>, axes: [usize; 4]) -> Self {
        assert_eq!(x.ndim(), 4, "PermSrc: rank-4 arrays only");
        let mut seen = [false; 4];
        for &a in &axes {
            assert!(a < 4 && !seen[a], "PermSrc: {axes:?} is not a permutation");
            seen[a] = true;
        }
        let data = x
            .as_slice()
            .expect("PermSrc: the source must be C-contiguous");
        let (sh, st) = (x.shape(), x.strides());
        let mut dims = [0; 4];
        let mut strides = [0; 4];
        for q in 0..4 {
            dims[q] = sh[axes[q]];
            strides[q] = st[axes[q]] as usize;
        }
        Self {
            data,
            dims,
            strides,
        }
    }

    /// `x` in its own axis order.
    pub fn id(x: &'a ArrayD<f64>) -> Self {
        Self::new(x, [0, 1, 2, 3])
    }

    /// The extents this source presents (the output shape it must match).
    pub fn dims(&self) -> [usize; 4] {
        self.dims
    }
}

/// The axis map of `permute(permute(x, p), g)` as one permutation of `x`:
/// output axis `q` walks `x`'s axis `p[g[q]]`.
pub const fn compose(p: [usize; 4], g: [usize; 4]) -> [usize; 4] {
    [p[g[0]], p[g[1]], p[g[2]], p[g[3]]]
}

fn check_dims(dims: [usize; 4], srcs: &[PermSrc]) {
    assert!(
        srcs.len() <= COMBINE_MAX_SOURCES,
        "combine4: at most {COMBINE_MAX_SOURCES} sources"
    );
    for (s, src) in srcs.iter().enumerate() {
        assert_eq!(
            src.dims, dims,
            "combine4: source {s} presents {:?}, the output is {dims:?}",
            src.dims
        );
    }
}

/// `out[e] = f(out[e], [srcs[s][e] for s])` over every element `e` of the
/// C-contiguous rank-4 `out`, in one pass (parallel over the first two output
/// axes when large). `out` may be read through a source too only at the SAME
/// element, which is what `f`'s first argument is for.
pub fn combine4_into<F>(out: &mut ArrayD<f64>, srcs: &[PermSrc], f: F)
where
    F: Fn(f64, &[f64]) -> f64 + Sync,
{
    assert_eq!(out.ndim(), 4, "combine4_into: rank-4 output only");
    let sh = out.shape();
    let dims = [sh[0], sh[1], sh[2], sh[3]];
    check_dims(dims, srcs);
    let buf = out
        .as_slice_mut()
        .expect("combine4_into: the output must be C-contiguous");
    let slab = dims[2] * dims[3];
    if slab == 0 || buf.is_empty() {
        return;
    }
    let n = srcs.len();
    let run = |row: usize, chunk: &mut [f64]| {
        let (i0, i1) = (row / dims[1], row % dims[1]);
        let mut base = [0usize; COMBINE_MAX_SOURCES];
        for (s, src) in srcs.iter().enumerate() {
            base[s] = i0 * src.strides[0] + i1 * src.strides[1];
        }
        let mut v = [0.0f64; COMBINE_MAX_SOURCES];
        let mut e = 0;
        for i2 in 0..dims[2] {
            for i3 in 0..dims[3] {
                for s in 0..n {
                    let src = &srcs[s];
                    v[s] = src.data[base[s] + i2 * src.strides[2] + i3 * src.strides[3]];
                }
                chunk[e] = f(chunk[e], &v[..n]);
                e += 1;
            }
        }
    };
    let parallel = buf.len() >= PAR_MIN_ELEMS
        && rayon::current_num_threads() >= 2
        && rayon::current_thread_index().is_none();
    if parallel {
        buf.par_chunks_mut(slab)
            .enumerate()
            .for_each(|(row, chunk)| run(row, chunk));
    } else {
        buf.chunks_mut(slab)
            .enumerate()
            .for_each(|(row, chunk)| run(row, chunk));
    }
}

/// A fresh C-contiguous array of the sources' shape with
/// `out[e] = f([srcs[s][e] for s])`. See [`combine4_into`].
pub fn combine4<F>(srcs: &[PermSrc], f: F) -> ArrayD<f64>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    assert!(!srcs.is_empty(), "combine4: needs at least one source");
    let dims = srcs[0].dims;
    let mut out = ArrayD::<f64>::zeros(IxDyn(&dims));
    combine4_into(&mut out, srcs, |_, v| f(v));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permute_to_owned;

    fn arr(dims: [usize; 4], seed: u64) -> ArrayD<f64> {
        let mut s = seed;
        ArrayD::from_shape_fn(IxDyn(&dims), |_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        })
    }

    fn perm(x: &ArrayD<f64>, ax: [usize; 4]) -> ArrayD<f64> {
        permute_to_owned(x.view().permuted_axes(IxDyn(&ax)))
    }

    /// The operator chain it replaces, element for element, at a size that
    /// takes the parallel path and one that does not.
    #[test]
    fn combine_is_bit_identical_to_the_operator_chain() {
        for (no, nv) in [(3usize, 5usize), (9, 31)] {
            let e1 = arr([no, nv, nv, no], 1); // k,c,a,i
            let e2 = arr([no, nv, no, nv], 2); // k,c,i,a
            let e3 = arr([nv, no, no, nv], 3); // c,k,i,a
            let a1 = perm(&e1, [2, 0, 3, 1]);
            let a2 = perm(&e2, [3, 0, 2, 1]);
            let a3 = perm(&e3, [3, 1, 2, 0]);
            let want = &(&a1 - &a2) - &(0.5 * &a3);
            let got = combine4(
                &[
                    PermSrc::new(&e1, [2, 0, 3, 1]),
                    PermSrc::new(&e2, [3, 0, 2, 1]),
                    PermSrc::new(&e3, [3, 1, 2, 0]),
                ],
                |v| (v[0] - v[1]) - 0.5 * v[2],
            );
            assert_eq!(got.shape(), want.shape());
            assert!(got
                .iter()
                .zip(&want)
                .all(|(g, w)| g.to_bits() == w.to_bits()));

            // In place, with a composed (permute-then-transpose) source:
            // r = (r + t) + t.transpose(1,0,3,2), t = perm(e, [1,2,0,3]).
            let e = arr([nv, no, no, nv], 4); // a,i,j,b
            let t = perm(&e, [1, 2, 0, 3]);
            let mut r = arr([no, no, nv, nv], 5);
            let want = &(&r + &t) + &perm(&t, [1, 0, 3, 2]);
            combine4_into(
                &mut r,
                &[
                    PermSrc::new(&e, [1, 2, 0, 3]),
                    PermSrc::new(&e, compose([1, 2, 0, 3], [1, 0, 3, 2])),
                ],
                |old, v| (old + v[0]) + v[1],
            );
            assert!(r.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()));
        }
    }

    #[test]
    #[should_panic(expected = "presents")]
    fn mismatched_shapes_are_refused() {
        let a = arr([2, 3, 4, 5], 1);
        let b = arr([2, 3, 4, 5], 2);
        let _ = combine4(&[PermSrc::id(&a), PermSrc::new(&b, [1, 0, 2, 3])], |v| {
            v[0] + v[1]
        });
    }
}
