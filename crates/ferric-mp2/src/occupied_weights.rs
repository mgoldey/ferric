//! The weights of the occupied gate ([`crate::ragged::occupied_gate`]) from the
//! integrals themselves.
//!
//! The gate of pair `(i, j)` reads
//!
//! `n_ij = Σ_{k ≠ i} F_ik J_kj + Σ_{k ≠ j} J_ik F_kj`,
//!
//! where no index is a virtual: element `[a, b]` of every `n_ij` needs element
//! `[a, b]` of every `J_kj` and nothing else. So the work goes over TILES, one
//! block `A` of virtuals by another block `B`: a tile holds `J_kj[A, B]` of all
//! ordered pairs, gets `F J + J F` by two products with the small matrix of the
//! couplings, and leaves only the nonzero weights behind. `J_jk[B, A]` is the
//! transpose of `J_kj[A, B]`, so the tiles with `A ≤ B` make every integral once.
//!
//! A panel of all `J_kj` at one `j` would not do: it has the first sum of the
//! pairs `(i, j)`, and the second one is in panel `i`.
//!
//! The blocks of virtuals hold whole sets of near levels
//! ([`NearLevels::groups`]), because the gate is averaged over them. Their width
//! follows from the shape alone, so the weights do not depend on the memory or on
//! the threads.

use crate::cutoff::Cutoff;
use crate::near_levels::NearLevels;
use ferric_core::exec::Exec;
use ferric_core::memory::pool::Reservation;
use ferric_core::FerricError;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, Axis};

/// The integrals of every ordered pair of occupieds over a tile of virtuals.
pub trait TileSource: Sync {
    /// `out[(k·|A| + a, j·|B| + b)] = J_kj[A[a], B[b]]`, with the scale of the
    /// amplitude equations. `out` is zero on entry.
    fn fill(
        &self,
        a: &[usize],
        b: &[usize],
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError>;
}

/// The integrals `scale · B_iᵀ B_j` of a whitened factor `(rows, no·nv)`.
pub struct FactorTiles<'a> {
    pub b: ArrayView2<'a, f64>,
    pub nv: usize,
    pub scale: f64,
}

/// The columns `(k, of[a])` of the factor `b` for every occupied `k`, in that
/// order.
fn columns_of(b: ArrayView2<'_, f64>, nv: usize, occupied: &[usize], of: &[usize]) -> Array2<f64> {
    let columns: Vec<usize> = occupied
        .iter()
        .flat_map(|&k| of.iter().map(move |&a| k * nv + a))
        .collect();
    b.select(Axis(1), &columns)
}

impl TileSource for FactorTiles<'_> {
    /// One product per run of [`OCCUPIED_ROWS`] occupieds over all of `B`.
    fn fill(
        &self,
        a: &[usize],
        b: &[usize],
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError> {
        let occupied: Vec<usize> = (0..self.b.ncols() / self.nv.max(1)).collect();
        let right = columns_of(self.b, self.nv, &occupied, b);
        let rows = (OCCUPIED_ROWS * a.len()).max(1);
        let jobs = occupied
            .chunks(OCCUPIED_ROWS)
            .zip(out.axis_chunks_iter_mut(Axis(0), rows))
            .collect::<Vec<_>>();
        Exec::kernel().tiles_into(jobs, |(of, mut out): (&[usize], ArrayViewMut2<'_, f64>)| {
            let left = columns_of(self.b, self.nv, of, a);
            general_mat_mul(self.scale, &left.t(), &right, 0.0, &mut out);
        });
        Ok(())
    }
}

/// Occupied rows of one product with the coupling matrix, and of one integral
/// product of [`FactorTiles`].
const OCCUPIED_ROWS: usize = 8;

/// The largest width of a block of virtuals.
const LARGEST_BLOCK: usize = 64;

/// What the weights are made of besides the integrals.
pub struct GateInput<'a> {
    pub f_oo: &'a Array2<f64>,
    /// The diagonals of the two Fock blocks.
    pub energies: (&'a [f64], &'a [f64]),
    pub near: &'a NearLevels,
    /// A smooth cutoff.
    pub cut: Cutoff,
    /// κ of the gate ([`crate::ragged::occupied_kappa`]).
    pub kappa: f64,
    /// The pairs `i ≤ j` that get weights. The sums over `k` run over every
    /// occupied, whether its pairs are among these or not.
    pub pairs: &'a [(usize, usize)],
}

/// The nonzero weights of one pair.
#[derive(Debug, Clone, Default, PartialEq)]
struct PairWeights {
    /// `a·nv + b` with `a ≤ b`: the weight of `[a, b]` and of `[b, a]`.
    at: Vec<u32>,
    w: Vec<f64>,
}

/// The nonzero weights of the occupied gate of every pair.
#[derive(Debug)]
pub struct OccupiedWeights {
    no: usize,
    nv: usize,
    /// For `i·no + j`, `i ≤ j`, the entry of `of_pair`; `u32::MAX` for none.
    number: Vec<u32>,
    of_pair: Vec<PairWeights>,
    /// Tiles made and the largest width of a block.
    pub n_tiles: usize,
    pub block: usize,
    _charge: Reservation,
}

/// Bytes of one tile of blocks up to `block` virtuals beside its source: the
/// integrals and their couplings.
fn tile_bytes(no: usize, block: usize) -> usize {
    2 * 8 * (no * block).saturating_mul(no * block)
}

/// Bytes the columns gathered by [`FactorTiles`] take at most, on both sides.
pub fn factor_tile_bytes(no: usize, rows: usize, block: usize) -> usize {
    2 * 8 * no * rows * block
}

/// The virtuals in blocks of whole near-level groups. The width is the largest of
/// 64, 32, … 1 at which one tile and `source(width)` bytes stay within `cap`; a
/// larger group makes its block larger.
pub fn virtual_blocks(
    near: &NearLevels,
    (no, nv): (usize, usize),
    source: impl Fn(usize) -> usize,
    cap: usize,
) -> Vec<Vec<usize>> {
    let groups = near.groups(nv);
    let mut width = LARGEST_BLOCK;
    loop {
        let blocks = packed(&groups, width);
        let most = widest(&blocks);
        if width == 1 || tile_bytes(no, most).saturating_add(source(most)) <= cap {
            return blocks;
        }
        width /= 2;
    }
}

/// `groups` joined in order to blocks of at most `width`, each ascending.
fn packed(groups: &[Vec<usize>], width: usize) -> Vec<Vec<usize>> {
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for group in groups {
        match blocks.last_mut() {
            Some(last) if last.len() + group.len() <= width => last.extend(group),
            _ => blocks.push(group.clone()),
        }
    }
    blocks.iter_mut().for_each(|b| b.sort_unstable());
    blocks
}

fn widest(blocks: &[Vec<usize>]) -> usize {
    blocks.iter().map(Vec::len).max().unwrap_or(0)
}

/// `F J + J F` of one tile `g` of blocks with `na` and `nb` virtuals, `f` the
/// couplings without their diagonal.
fn couplings_of_tile(f: &Array2<f64>, g: &Array2<f64>, (na, nb): (usize, usize)) -> Array2<f64> {
    let no = f.nrows();
    let of_k = na * no * nb;
    // F_oo is symmetric up to rounding only: J F reads its columns
    let f_t = f.t().as_standard_layout().into_owned();
    let g_flat = g
        .view()
        .into_shape_with_order((no, of_k))
        .expect("a tile is one array in standard layout");
    let mut n = Array2::<f64>::zeros(g.dim());
    let jobs: Vec<(usize, ArrayViewMut2<'_, f64>)> = n
        .axis_chunks_iter_mut(Axis(0), (OCCUPIED_ROWS * na).max(1))
        .enumerate()
        .collect();
    Exec::kernel().tiles_into(jobs, |(c, mut n): (usize, ArrayViewMut2<'_, f64>)| {
        let (first, rows) = (c * OCCUPIED_ROWS, n.nrows() / na);
        {
            let mut n = n
                .view_mut()
                .into_shape_with_order((rows, of_k))
                .expect("whole rows of a standard array");
            let f = f.slice(s![first..first + rows, ..]);
            general_mat_mul(1.0, &f, &g_flat, 0.0, &mut n);
        }
        for (r, row) in n.rows_mut().into_iter().enumerate() {
            let g = g.row(first * na + r);
            let g = g.into_shape_with_order((no, nb)).expect("one row");
            let mut row = row.into_shape_with_order((no, nb)).expect("one row");
            general_mat_mul(1.0, &f_t, &g, 1.0, &mut row);
        }
    });
    n
}

impl GateInput<'_> {
    /// The nonzero weights of the occupied gate of [`GateInput::pairs`], over the
    /// `blocks` of [`virtual_blocks`]. `source_bytes` is what `source` holds
    /// beside its tile.
    ///
    /// The bytes of a tile are charged to the pool if it has them. If not, the
    /// run goes on and says so: the widths do not follow the memory, since the
    /// weights would then follow it in their last digits.
    pub fn weights(
        &self,
        blocks: &[Vec<usize>],
        source: &dyn TileSource,
        source_bytes: usize,
    ) -> Result<OccupiedWeights, FerricError> {
        let (no, nv) = (self.energies.0.len(), self.energies.1.len());
        assert!(self.kappa > 0.0, "occupied gate: kappa must be positive");
        assert!(nv < 1 << 16, "occupied gate: more than 65535 virtuals");
        let mut f = self.f_oo.clone();
        f.diag_mut().fill(0.0);
        let mut number = vec![u32::MAX; no * no];
        for (p, &(i, j)) in self.pairs.iter().enumerate() {
            debug_assert!(i <= j, "pairs are listed with i <= j");
            number[i * no + j] = p as u32;
        }
        let mut of_pair = vec![PairWeights::default(); self.pairs.len()];
        let block = widest(blocks);
        let tile = soft_charge(
            "local MP2 tile of the occupied gate",
            tile_bytes(no, block) + source_bytes,
        );
        let mut n_tiles = 0;
        for (x, a) in blocks.iter().enumerate() {
            for b in &blocks[x..] {
                let mut g = Array2::<f64>::zeros((no * a.len(), no * b.len()));
                source.fill(a, b, g.view_mut())?;
                let n = couplings_of_tile(&f, &g, (a.len(), b.len()));
                drop(g);
                self.collect(&n, (a, b), &mut of_pair);
                n_tiles += 1;
            }
        }
        drop(tile);
        let held = of_pair.iter().map(|p| 12 * p.at.len()).sum();
        of_pair.iter_mut().for_each(|p| {
            p.at.shrink_to_fit();
            p.w.shrink_to_fit();
        });
        Ok(OccupiedWeights {
            no,
            nv,
            number,
            of_pair,
            n_tiles,
            block,
            _charge: soft_charge("local MP2 weights of the occupied gate", held),
        })
    }

    /// Add the nonzero weights of the tile of couplings `n` to those of each pair.
    fn collect(&self, n: &Array2<f64>, tile: (&[usize], &[usize]), of_pair: &mut [PairWeights]) {
        const PAIRS: usize = 16;
        let jobs = self
            .pairs
            .chunks(PAIRS)
            .zip(of_pair.chunks_mut(PAIRS))
            .collect::<Vec<_>>();
        Exec::kernel().tiles_into(
            jobs,
            |(pairs, out): (&[(usize, usize)], &mut [PairWeights])| {
                for (&ij, out) in pairs.iter().zip(out) {
                    self.pair_on_tile(n, ij, tile, out);
                }
            },
        );
    }

    /// The nonzero weights of one pair on one tile.
    fn pair_on_tile(
        &self,
        n: &Array2<f64>,
        (i, j): (usize, usize),
        (a, b): (&[usize], &[usize]),
        out: &mut PairWeights,
    ) {
        let (fo, fv) = self.energies;
        let nv = fv.len() as u32;
        // n_ij[b, a] = n_ji[a, b], and that is on this tile too
        let gate = |i: usize, j: usize| {
            let (na, nb) = (a.len(), b.len());
            let n = n.slice(s![i * na..(i + 1) * na, j * nb..(j + 1) * nb]);
            let o = Array2::from_shape_fn((na, nb), |(r, c)| {
                n[(r, c)] / ((fv[a[r]] + fv[b[c]] - fo[i] - fo[j]) * self.kappa)
            });
            self.near.average_block(&o, (a, b))
        };
        let (o, swapped) = (gate(i, j), gate(j, i));
        let square = std::ptr::eq(a, b);
        for ((r, c), &x) in o.indexed_iter() {
            if square && r > c {
                continue;
            }
            let w = self.cut.weight(x, swapped[(r, c)]);
            if w > 0.0 {
                let (p, q) = (a[r].min(b[c]) as u32, a[r].max(b[c]) as u32);
                out.at.push(p * nv + q);
                out.w.push(w);
            }
        }
    }
}

/// `bytes` from the pool, or a note that they are held without room.
fn soft_charge(label: &str, bytes: usize) -> Reservation {
    let charge = ferric_mo::ov_store::charge_mo_side_soft(label, bytes);
    if charge.is_inert() && ferric_core::memory::pool::global().is_some() {
        eprintln!(
            "{label}: the memory budget has no room for its {:.3} GB; the run goes on (same \
             energy)",
            bytes as f64 / 1e9
        );
    }
    charge
}

impl OccupiedWeights {
    /// The weights of pair `(i, j)`, `i ≤ j`, on the square of the virtuals `cand`
    /// (ascending).
    pub fn on(&self, (i, j): (usize, usize), cand: &[usize]) -> Array2<f64> {
        let mut w = Array2::<f64>::zeros((cand.len(), cand.len()));
        let Some(of) = self.of_pair.get(self.number[i * self.no + j] as usize) else {
            return w;
        };
        let mut position = vec![usize::MAX; self.nv];
        for (r, &a) in cand.iter().enumerate() {
            position[a] = r;
        }
        for (&at, &x) in of.at.iter().zip(&of.w) {
            let at = at as usize;
            let (r, c) = (position[at / self.nv], position[at % self.nv]);
            if r != usize::MAX && c != usize::MAX {
                w[(r, c)] = x;
                w[(c, r)] = x;
            }
        }
        w
    }

    /// The virtuals with a nonzero weight in pair `(i, j)`, `i ≤ j`, ascending.
    pub fn virtuals(&self, (i, j): (usize, usize)) -> Vec<usize> {
        let mut any = vec![false; self.nv];
        if let Some(of) = self.of_pair.get(self.number[i * self.no + j] as usize) {
            for &at in &of.at {
                any[at as usize / self.nv] = true;
                any[at as usize % self.nv] = true;
            }
        }
        (0..self.nv).filter(|&a| any[a]).collect()
    }

    /// Bytes of all weights.
    pub fn bytes(&self) -> usize {
        self.of_pair.iter().map(|p| 12 * p.at.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ragged::{occupied_couplings, occupied_gate};

    const NO: usize = 5;
    const NV: usize = 11;

    struct Case {
        b: Array2<f64>,
        f_oo: Array2<f64>,
        fo: Vec<f64>,
        fv: Vec<f64>,
        near: NearLevels,
        pairs: Vec<(usize, usize)>,
        cut: Cutoff,
    }

    fn case() -> Case {
        let b = Array2::from_shape_fn((17, NO * NV), |(p, x)| {
            // sizes over three decades, so that weights of 0, 1 and between occur
            let size = 10f64.powf(-1.5 * ((x % NV) as f64 / NV as f64) - 0.7);
            size * ((7 * p + 3 * x + p * x) as f64).sin()
        });
        // not symmetric to the last digits, as a computed Fock matrix
        let f_oo = Array2::from_shape_fn((NO, NO), |(i, k)| match i == k {
            true => -1.0 + 0.1 * i as f64,
            false => 0.2 / (1.0 + i as f64 + k as f64) + 1e-16 * i as f64,
        });
        let fv: Vec<f64> = [0.2, 0.3, 0.4, 0.5, 0.6, 1.0, 1.02, 1.3, 1.0, 1.05, 1.5].to_vec();
        let near = NearLevels::new(&[0, 0, 0, 1, 1, 1], &fv);
        assert!(!near.is_trivial());
        Case {
            fo: f_oo.diag().to_vec(),
            b,
            f_oo,
            fv,
            near,
            pairs: (0..NO)
                .flat_map(|i| (i..NO).map(move |j| (i, j)))
                .filter(|&p| p != (1, 3))
                .collect(),
            cut: Cutoff {
                eps: 2e-2,
                ratio: 2.0,
            },
        }
    }

    impl Case {
        fn input(&self) -> GateInput<'_> {
            GateInput {
                f_oo: &self.f_oo,
                energies: (&self.fo, &self.fv),
                near: &self.near,
                cut: self.cut,
                kappa: 0.8,
                pairs: &self.pairs,
            }
        }

        fn weights(&self, width: usize) -> OccupiedWeights {
            let source = FactorTiles {
                b: self.b.view(),
                nv: NV,
                scale: 2.0,
            };
            let blocks = packed(&self.near.groups(NV), width);
            self.input().weights(&blocks, &source, 0).unwrap()
        }

        /// The weights pair by pair, from the numerator over all blocks.
        fn by_pair(&self, ij: (usize, usize)) -> Array2<f64> {
            let j = self.b.t().dot(&self.b) * 2.0;
            let block =
                |k: usize, l: usize| j.slice(s![k * NV..(k + 1) * NV, l * NV..(l + 1) * NV]);
            let all: Vec<usize> = (0..NV).collect();
            let n = occupied_couplings(&self.f_oo, ij, block);
            let e = (self.fo[ij.0], self.fo[ij.1]);
            let o = self
                .near
                .average(&occupied_gate(n, &all, e, &self.fv, 0.8), &all);
            self.cut.weights(&[&o])
        }
    }

    fn off(x: &Array2<f64>, y: &Array2<f64>) -> f64 {
        (x - y).iter().fold(0.0, |m, d| m.max(d.abs()))
    }

    /// The tiles give the weights of the pair-by-pair gate at every block width.
    #[test]
    fn tiles_give_the_weights_of_the_pair_by_pair_gate() {
        let c = case();
        let all: Vec<usize> = (0..NV).collect();
        let (mut whole, mut between, mut none) = (0, 0, 0);
        for width in [1, 3, 64] {
            let got = c.weights(width);
            for &ij in &c.pairs {
                let want = c.by_pair(ij);
                let w = got.on(ij, &all);
                assert!(off(&w, &want) < 1e-12, "width {width}, {ij:?}");
                assert_eq!(w, w.t(), "{ij:?}");
                whole += want.iter().filter(|&&w| w == 1.0).count();
                none += want.iter().filter(|&&w| w == 0.0).count();
                between += want.iter().filter(|&&w| w > 0.0 && w < 1.0).count();
            }
        }
        assert!(
            whole > 0 && between > 0 && none > 0,
            "{whole} {between} {none}"
        );
    }

    /// A pair that is not asked for has no weights, yet its integrals are in the
    /// sums of the others.
    #[test]
    fn a_pair_left_out_still_couples() {
        let mut c = case();
        let all: Vec<usize> = (0..NV).collect();
        assert_eq!(c.weights(4).on((1, 3), &all).sum(), 0.0);
        c.pairs = vec![(0, 3)];
        assert!(off(&c.weights(4).on((0, 3), &all), &c.by_pair((0, 3))) < 1e-12);
    }

    /// The candidates pick rows and columns; their list covers every weight.
    #[test]
    fn candidates_pick_out_of_the_square() {
        let c = case();
        let got = c.weights(4);
        let all: Vec<usize> = (0..NV).collect();
        let ij = (0, 2);
        let few = [1, 4, 6, 9];
        let square = got.on(ij, &all);
        let want = square.select(Axis(0), &few).select(Axis(1), &few);
        assert_eq!(got.on(ij, &few), want);
        let virtuals = got.virtuals(ij);
        for ((a, b), &w) in square.indexed_iter() {
            assert!(w == 0.0 || (virtuals.contains(&a) && virtuals.contains(&b)));
        }
    }

    /// Whole groups stay together, and the width follows the cap down to them.
    #[test]
    fn blocks_hold_whole_groups_within_the_cap() {
        let c = case();
        let blocks = |cap: usize| virtual_blocks(&c.near, (NO, NV), |w| 8 * w, cap);
        let one = blocks(usize::MAX);
        assert_eq!(one.len(), 1);
        let small = blocks(0);
        let largest_group = widest(&c.near.groups(NV));
        assert_eq!(widest(&small), largest_group);
        let cap = tile_bytes(NO, 8) + 64;
        assert!(widest(&blocks(cap)) <= 8);
        for blocks in [one, small] {
            let mut every: Vec<usize> = blocks.concat();
            every.sort_unstable();
            assert_eq!(every, (0..NV).collect::<Vec<_>>());
        }
    }
}
