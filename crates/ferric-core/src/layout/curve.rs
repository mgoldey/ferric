//! The spatial curve: a generalized Hilbert ("gilbert") curve on a
//! rectangular grid of fixed-size cells, [`CurveFrame`], and
//! [`spatial_order`].
//!
//! The curve follows J. Červený's `gilbert3d` (BSD-2), so a long thin box gets
//! a curve that runs along its long axis instead of folding a cube curve across
//! it. A point's key is the rank of its cell along the curve, computed by
//! recursive descent (no cell table). Ordering is by `(key, input index)`, a
//! total order on integers, so the result does not depend on the sort
//! algorithm or the thread count (design `ordering-sparsity.md` §4.2, §5).

use ndarray::ArrayView2;
use rayon::prelude::*;

use super::Permutation;
use crate::FerricError;

/// Default cell edge for [`CurveFrame::around`] (bohr).
pub const DEFAULT_CELL_BOHR: f64 = 2.0;

/// Largest number of cells per axis a frame accepts (keys stay well inside u64).
const MAX_CELLS_PER_AXIS: u64 = 1 << 20;

/// Which layout a sorted axis uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpatialOrder {
    /// Keep the input order.
    Input,
    /// Sort on the generalized Hilbert curve with cells of `cell_bohr`.
    Curve {
        /// Cell edge (bohr).
        cell_bohr: f64,
    },
}

impl Default for SpatialOrder {
    fn default() -> Self {
        Self::Curve {
            cell_bohr: DEFAULT_CELL_BOHR,
        }
    }
}

/// The grid the curve runs on. Build it ONCE from the atoms and reuse it for
/// every point set that must share the curve (atoms, shells, aux shells,
/// orbital centroids, pair centres), so their tiles line up.
#[derive(Clone, Debug, PartialEq)]
pub struct CurveFrame {
    lo: [f64; 3],
    cell: f64,
    dims: [u32; 3],
}

impl CurveFrame {
    /// The frame whose lower corner is the componentwise minimum of `atoms`
    /// and whose grid of `cell_bohr` cells covers all of them:
    /// `dims[k] = floor((max_k − lo_k) / cell) + 1`.
    ///
    /// Errors on an empty point set, a non-finite coordinate, a non-positive
    /// or non-finite cell, or a grid wider than 2²⁰ cells on an axis.
    pub fn around(atoms: &[[f64; 3]], cell_bohr: f64) -> Result<Self, FerricError> {
        if !(cell_bohr.is_finite() && cell_bohr > 0.0) {
            return Err(FerricError::General(format!(
                "CurveFrame: cell edge must be finite and positive, got {cell_bohr}"
            )));
        }
        if atoms.is_empty() {
            return Err(FerricError::General("CurveFrame: no points".into()));
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in atoms {
            for k in 0..3 {
                if !p[k].is_finite() {
                    return Err(FerricError::General(format!(
                        "CurveFrame: non-finite coordinate {p:?}"
                    )));
                }
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mut dims = [0u32; 3];
        for k in 0..3 {
            let n = ((hi[k] - lo[k]) / cell_bohr).floor() as u64 + 1;
            if n > MAX_CELLS_PER_AXIS {
                return Err(FerricError::General(format!(
                    "CurveFrame: {n} cells on axis {k} (extent {:.3e} bohr, cell {cell_bohr}) \
                     exceeds {MAX_CELLS_PER_AXIS}",
                    hi[k] - lo[k]
                )));
            }
            dims[k] = n as u32;
        }
        Ok(Self {
            lo,
            cell: cell_bohr,
            dims,
        })
    }

    /// Lower corner of cell (0, 0, 0) (bohr).
    pub fn lo(&self) -> [f64; 3] {
        self.lo
    }

    /// Cell edge (bohr).
    pub fn cell(&self) -> f64 {
        self.cell
    }

    /// Cells per axis.
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// The cell holding `p`, clamped onto the grid (a point outside the frame
    /// takes the nearest boundary cell; a NaN coordinate maps to cell 0).
    pub fn cell_of(&self, p: [f64; 3]) -> [u32; 3] {
        std::array::from_fn(|k| {
            let q = ((p[k] - self.lo[k]) / self.cell).floor();
            // `as` saturates (NaN → 0), then clamp to the grid.
            (q.max(0.0) as u64).min(self.dims[k] as u64 - 1) as u32
        })
    }

    /// Rank along the curve of the cell holding `p` (see [`Self::cell_of`]).
    pub fn key(&self, p: [f64; 3]) -> u64 {
        cell_rank(self.dims, self.cell_of(p))
    }
}

/// The permutation that sorts `points` by `(frame.key(p), input index)`.
/// `order[new] = old` as in [`Permutation`]. A pure function of the points
/// and the frame: identical for every thread count and sort algorithm.
pub fn spatial_order(points: &[[f64; 3]], frame: &CurveFrame) -> Permutation {
    let mut keyed: Vec<(u64, usize)> = points
        .par_iter()
        .enumerate()
        .map(|(i, &p)| (frame.key(p), i))
        .collect();
    keyed.par_sort_unstable();
    Permutation::from_order(keyed.into_iter().map(|(_, i)| i).collect())
        .expect("a sort of 0..n is a permutation")
}

/// Rows of an `(n, 3)` array as points (e.g. the centroid arrays of
/// `orbital_moments` or a Boys localization).
///
/// # Panics
/// If the array does not have 3 columns.
pub fn rows_as_points(a: ArrayView2<f64>) -> Vec<[f64; 3]> {
    assert_eq!(
        a.ncols(),
        3,
        "rows_as_points: expected 3 columns, got {}",
        a.ncols()
    );
    a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect()
}

/// Every cell of a `dims` grid in curve order (`dims[k] ≥ 1`). For tests and
/// prototyping; [`CurveFrame::key`] never builds this list.
pub fn curve_cells(dims: [u32; 3]) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity(dims.iter().map(|&d| d as usize).product());
    walk(root(dims), &mut out);
    out
}

// ---------------------------------------------------------------------------
// gilbert3d, as a node → children rule shared by the walk and the rank.
// ---------------------------------------------------------------------------

type V3 = [i64; 3];

/// A box of cells spanned from `o` by three axis-aligned signed vectors; the
/// curve enters at `o` and runs first along `a`.
#[derive(Clone, Copy, Debug)]
struct Node {
    o: V3,
    a: V3,
    b: V3,
    c: V3,
}

// Lives on the stack for one descent step; boxing the children would cost
// an allocation per level.
#[allow(clippy::large_enum_variant)]
enum Split {
    /// `len` cells from `o` in steps of the unit vector `step`.
    Line { o: V3, step: V3, len: i64 },
    /// Children in curve order (`n` of `kids` are used).
    Boxes { kids: [Node; 5], n: usize },
}

fn add(x: V3, y: V3) -> V3 {
    [x[0] + y[0], x[1] + y[1], x[2] + y[2]]
}
fn sub(x: V3, y: V3) -> V3 {
    [x[0] - y[0], x[1] - y[1], x[2] - y[2]]
}
fn neg(x: V3) -> V3 {
    [-x[0], -x[1], -x[2]]
}
fn sgn(x: V3) -> V3 {
    x.map(i64::signum)
}
/// Python's `//2` (floor division).
fn half(x: V3) -> V3 {
    x.map(|v| v.div_euclid(2))
}
fn extent(x: V3) -> i64 {
    (x[0] + x[1] + x[2]).abs()
}

fn root(dims: [u32; 3]) -> Node {
    let [w, h, d] = dims.map(i64::from);
    let o = [0, 0, 0];
    if w >= h && w >= d {
        Node {
            o,
            a: [w, 0, 0],
            b: [0, h, 0],
            c: [0, 0, d],
        }
    } else if h >= w && h >= d {
        Node {
            o,
            a: [0, h, 0],
            b: [w, 0, 0],
            c: [0, 0, d],
        }
    } else {
        Node {
            o,
            a: [0, 0, d],
            b: [w, 0, 0],
            c: [0, h, 0],
        }
    }
}

fn size(n: &Node) -> u64 {
    (extent(n.a) * extent(n.b) * extent(n.c)) as u64
}

/// Whether cell `q` lies in the box. The three vectors are along distinct axes.
fn contains(n: &Node, q: V3) -> bool {
    [n.a, n.b, n.c].iter().all(|v| {
        let Some(ax) = (0..3).find(|&k| v[k] != 0) else {
            return false;
        };
        let (lo, hi) = if v[ax] > 0 {
            (n.o[ax], n.o[ax] + v[ax] - 1)
        } else {
            (n.o[ax] + v[ax] + 1, n.o[ax])
        };
        (lo..=hi).contains(&q[ax])
    })
}

fn split(n: &Node) -> Split {
    let Node { o, a, b, c } = *n;
    let (w, h, d) = (extent(a), extent(b), extent(c));
    let (da, db, dc) = (sgn(a), sgn(b), sgn(c));
    if h == 1 && d == 1 {
        return Split::Line {
            o,
            step: da,
            len: w,
        };
    }
    if w == 1 && d == 1 {
        return Split::Line {
            o,
            step: db,
            len: h,
        };
    }
    if w == 1 && h == 1 {
        return Split::Line {
            o,
            step: dc,
            len: d,
        };
    }
    let (mut a2, mut b2, mut c2) = (half(a), half(b), half(c));
    if extent(a2) % 2 == 1 && w > 2 {
        a2 = add(a2, da);
    }
    if extent(b2) % 2 == 1 && h > 2 {
        b2 = add(b2, db);
    }
    if extent(c2) % 2 == 1 && d > 2 {
        c2 = add(c2, dc);
    }
    let nd = |o, a, b, c| Node { o, a, b, c };
    let pad = nd(o, a, b, c);
    if 2 * w > 3 * h && 2 * w > 3 * d {
        Split::Boxes {
            kids: [
                nd(o, a2, b, c),
                nd(add(o, a2), sub(a, a2), b, c),
                pad,
                pad,
                pad,
            ],
            n: 2,
        }
    } else if 3 * h > 4 * d {
        Split::Boxes {
            kids: [
                nd(o, b2, c, a2),
                nd(add(o, b2), a, sub(b, b2), c),
                nd(
                    add(o, add(sub(a, da), sub(b2, db))),
                    neg(b2),
                    c,
                    neg(sub(a, a2)),
                ),
                pad,
                pad,
            ],
            n: 3,
        }
    } else if 3 * d > 4 * h {
        Split::Boxes {
            kids: [
                nd(o, c2, a2, b),
                nd(add(o, c2), a, b, sub(c, c2)),
                nd(
                    add(o, add(sub(a, da), sub(c2, dc))),
                    neg(c2),
                    neg(sub(a, a2)),
                    b,
                ),
                pad,
                pad,
            ],
            n: 3,
        }
    } else {
        Split::Boxes {
            kids: [
                nd(o, b2, c2, a2),
                nd(add(o, b2), c, a2, sub(b, b2)),
                nd(
                    add(o, add(sub(b2, db), sub(c, dc))),
                    a,
                    neg(b2),
                    neg(sub(c, c2)),
                ),
                nd(
                    add(o, add(add(sub(a, da), b2), sub(c, dc))),
                    neg(c),
                    neg(sub(a, a2)),
                    sub(b, b2),
                ),
                nd(
                    add(o, add(sub(a, da), sub(b2, db))),
                    neg(b2),
                    c2,
                    neg(sub(a, a2)),
                ),
            ],
            n: 5,
        }
    }
}

fn walk(n: Node, out: &mut Vec<[u32; 3]>) {
    if size(&n) == 0 {
        return;
    }
    match split(&n) {
        Split::Line { o, step, len } => {
            let mut p = o;
            for _ in 0..len {
                out.push(p.map(|v| v as u32));
                p = add(p, step);
            }
        }
        Split::Boxes { kids, n } => {
            for k in &kids[..n] {
                walk(*k, out);
            }
        }
    }
}

/// Rank of `cell` along the curve of a `dims` grid, by recursive descent.
fn cell_rank(dims: [u32; 3], cell: [u32; 3]) -> u64 {
    let q = cell.map(i64::from);
    let mut node = root(dims);
    let mut base = 0u64;
    loop {
        match split(&node) {
            Split::Line { o, step, .. } => {
                let along: i64 = (0..3).map(|k| (q[k] - o[k]) * step[k]).sum();
                return base + along as u64;
            }
            Split::Boxes { kids, n } => {
                let mut next = None;
                for k in &kids[..n] {
                    let s = size(k);
                    if s == 0 {
                        continue;
                    }
                    if contains(k, q) {
                        next = Some(*k);
                        break;
                    }
                    base += s;
                }
                node = next.expect("gilbert children tile their parent box");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear(c: [u32; 3], dims: [u32; 3]) -> u64 {
        c[0] as u64 + dims[0] as u64 * (c[1] as u64 + dims[1] as u64 * c[2] as u64)
    }

    fn fnv(seq: impl Iterator<Item = u64>) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in seq {
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    /// The prototype `ordering_spike/gilbert.py` `curve(w, h, d)`, cell by
    /// cell: two curves listed in full (as linear cell indices x + W(y + Hz)),
    /// the rest as an FNV-1a hash of that sequence, all printed by the
    /// prototype.
    #[test]
    fn curve_matches_the_python_prototype_point_for_point() {
        let full: [([u32; 3], &[u64]); 2] = [
            (
                [4, 3, 2],
                &[
                    0, 12, 13, 1, 5, 17, 16, 4, 8, 20, 21, 9, 10, 22, 23, 11, 7, 19, 18, 6, 2, 14,
                    15, 3,
                ],
            ),
            (
                [7, 5, 3],
                &[
                    0, 1, 36, 35, 70, 71, 72, 73, 38, 3, 2, 37, 44, 9, 10, 45, 80, 79, 78, 77, 42,
                    43, 8, 7, 14, 49, 50, 15, 22, 57, 56, 21, 28, 63, 29, 64, 99, 98, 91, 84, 85,
                    92, 93, 86, 87, 94, 101, 66, 100, 65, 30, 31, 24, 59, 58, 23, 16, 51, 52, 17,
                    18, 53, 54, 19, 26, 61, 60, 25, 32, 67, 33, 68, 103, 102, 95, 96, 88, 89, 90,
                    97, 104, 69, 34, 27, 62, 55, 20, 13, 12, 47, 48, 83, 82, 81, 46, 11, 4, 39, 74,
                    75, 76, 41, 40, 5, 6,
                ],
            ),
        ];
        for (dims, want) in full {
            let got: Vec<u64> = curve_cells(dims).iter().map(|&c| linear(c, dims)).collect();
            assert_eq!(got, want, "dims {dims:?}");
        }
        let hashed: [([u32; 3], u64); 13] = [
            ([8, 8, 8], 0xca46fbdc081e61c5),
            ([40, 3, 2], 0x75f39277649e1325),
            ([13, 13, 13], 0xb416de5bf7a8407d),
            ([64, 6, 5], 0x4c35b3a450b3c6c5),
            ([3, 17, 2], 0x9779891ec21f66c4),
            ([1, 1, 9], 0x49614f10fb0856cd),
            ([5, 1, 1], 0xbde40bb18a01afc1),
            ([2, 9, 30], 0xfdba2384698832f9),
            ([6, 10, 4], 0x4359b9dcf0979fa5),
            ([1, 7, 3], 0x3aac68280f0d4dd1),
            ([2, 2, 2], 0xd93395f8fa7b7b65),
            ([1, 1, 1], 0xa8c7f832281a39c5),
            ([9, 2, 1], 0xb683f1ce30dcae84),
        ];
        for (dims, want) in hashed {
            let got = fnv(curve_cells(dims).iter().map(|&c| linear(c, dims)));
            assert_eq!(got, want, "dims {dims:?}");
        }
    }

    /// Seeded LCG, so the box list is fixed.
    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// On random boxes the curve visits every cell once, the descent rank of
    /// each cell is its position, and when every side is even every step moves
    /// to a face neighbour.
    #[test]
    fn curve_is_a_bijection_and_the_rank_inverts_it() {
        let mut s = 7u64;
        for trial in 0..60 {
            let even = trial % 2 == 0;
            let dims: [u32; 3] = std::array::from_fn(|_| {
                let v = 1 + (lcg(&mut s) % 12) as u32;
                if even {
                    2 * v.div_ceil(2)
                } else {
                    v
                }
            });
            let cells = curve_cells(dims);
            let n: usize = dims.iter().map(|&d| d as usize).product();
            assert_eq!(cells.len(), n, "dims {dims:?}");
            let mut seen = vec![false; n];
            for (k, &c) in cells.iter().enumerate() {
                let l = linear(c, dims) as usize;
                assert!(!seen[l], "dims {dims:?}: cell {c:?} twice");
                seen[l] = true;
                assert_eq!(cell_rank(dims, c), k as u64, "dims {dims:?} cell {c:?}");
            }
            if even {
                for w in cells.windows(2) {
                    let step: u32 = (0..3).map(|k| w[0][k].abs_diff(w[1][k])).sum();
                    assert_eq!(step, 1, "dims {dims:?}: step {:?} -> {:?}", w[0], w[1]);
                }
            }
        }
    }

    fn cloud(n: usize, seed: u64) -> Vec<[f64; 3]> {
        let mut s = seed;
        (0..n)
            .map(|_| std::array::from_fn(|_| (lcg(&mut s) % 20_000) as f64 * 1e-3))
            .collect()
    }

    #[test]
    fn frame_rejects_bad_input() {
        assert!(CurveFrame::around(&[], 2.0).is_err());
        assert!(CurveFrame::around(&[[0.0, f64::NAN, 0.0]], 2.0).is_err());
        assert!(CurveFrame::around(&[[0.0; 3]], 0.0).is_err());
        assert!(CurveFrame::around(&[[0.0; 3], [1e9, 0.0, 0.0]], 1.0).is_err());
        let f = CurveFrame::around(&[[0.0; 3], [4.0, 1.0, 0.5]], 2.0).unwrap();
        assert_eq!(f.dims(), [3, 1, 1]);
        // Outside points clamp onto the grid.
        assert_eq!(f.cell_of([-50.0, 50.0, f64::NAN]), [0, 0, 0]);
        assert_eq!(f.cell_of([50.0, 0.0, 0.0]), [2, 0, 0]);
    }

    #[test]
    fn spatial_order_is_the_same_on_every_thread_count() {
        let pts = cloud(3000, 11);
        let frame = CurveFrame::around(&pts, DEFAULT_CELL_BOHR).unwrap();
        let orders: Vec<Permutation> = [1, 2, 6]
            .iter()
            .map(|&t| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(t)
                    .build()
                    .unwrap()
                    .install(|| spatial_order(&pts, &frame))
            })
            .collect();
        assert_eq!(orders[0], orders[1]);
        assert_eq!(orders[0], orders[2]);
        // Keys never decrease along the order; ties ascend by input index.
        let o = &orders[0];
        for k in 1..o.len() {
            let (a, b) = (o.old_of(k - 1), o.old_of(k));
            let (ka, kb) = (frame.key(pts[a]), frame.key(pts[b]));
            assert!(ka < kb || (ka == kb && a < b));
        }
    }

    /// Relabeling the input only relabels the output: the sorted point
    /// sequence is the same, and tied points (same cell) keep their relative
    /// input order under the new labels.
    #[test]
    fn spatial_order_is_stable_under_relabeling_of_tied_points() {
        // Many points per 2-bohr cell, so ties are everywhere.
        let pts: Vec<[f64; 3]> = cloud(800, 3).iter().map(|p| p.map(|v| v * 0.3)).collect();
        let frame = CurveFrame::around(&pts, DEFAULT_CELL_BOHR).unwrap();
        let base = spatial_order(&pts, &frame);
        let mut s = 5u64;
        let mut relabel: Vec<usize> = (0..pts.len()).collect();
        for i in (1..relabel.len()).rev() {
            relabel.swap(i, (lcg(&mut s) as usize) % (i + 1));
        }
        let relabel = Permutation::from_order(relabel).unwrap();
        let moved = relabel.gather(&pts);
        let order = spatial_order(&moved, &frame);
        let keys = |v: &[[f64; 3]], p: &Permutation| -> Vec<u64> {
            p.gather(v).iter().map(|&q| frame.key(q)).collect()
        };
        assert_eq!(keys(&pts, &base), keys(&moved, &order));
        // Within a tie the new order is ascending in the NEW labels.
        for k in 1..order.len() {
            let (a, b) = (order.old_of(k - 1), order.old_of(k));
            if frame.key(moved[a]) == frame.key(moved[b]) {
                assert!(a < b);
            }
        }
        // Points that do not tie are placed identically.
        let distinct: Vec<[f64; 3]> = (0..40).map(|i| [i as f64 * 2.5, 0.0, 0.0]).collect();
        let frame = CurveFrame::around(&distinct, DEFAULT_CELL_BOHR).unwrap();
        let rel = Permutation::from_order((0..40).rev().collect()).unwrap();
        let a = spatial_order(&distinct, &frame);
        let b = spatial_order(&rel.gather(&distinct), &frame);
        assert_eq!(a.gather(&distinct), rel.then(&b).gather(&distinct));
    }

    #[test]
    fn rows_as_points_reads_rows() {
        let a = ndarray::arr2(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(
            rows_as_points(a.view()),
            vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        );
    }
}
