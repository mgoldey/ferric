//! Which rows and columns of the pair integrals `J_kj` are worth making.
//!
//! With `G` a matrix of [`SKETCH`] columns of Gaussian numbers, one row per virtual,
//! the mean square of row `a` of `J_kj G` is an estimate of the square norm of row `a` of
//! `J_kj`. `J_kj` is a product of two factors, so `J_kj G` needs the products of the
//! second one with `G` alone, and those of all partners stand side by side in one product
//! with the first. Derivation: `book/src/13-local-mp2/09-gate-sketch.md`.

use super::*;

/// Columns of `G`.
pub const SKETCH: usize = 8;

/// The rows of `G` for the virtuals `of`: numbers of the normal distribution that depend
/// on the index of the virtual alone.
pub fn gaussians(of: &[usize]) -> Array2<f64> {
    // SplitMix64, whose n-th output is a function of n
    let uniform = |n: u64| {
        let mut x = n.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let normal = |(r, c): (usize, usize)| {
        let n = 2 * (of[r] * SKETCH + c) as u64;
        (-2.0 * uniform(n).ln()).sqrt() * (std::f64::consts::TAU * uniform(n + 1)).cos()
    };
    Array2::from_shape_fn((of.len(), SKETCH), normal)
}

/// The sizes below which integrals are left out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SketchCut {
    /// A row or a column is made if its estimated norm is above this.
    pub row: f64,
    /// A pair is made if its largest estimated norm of a row or of a column is at least
    /// this.
    pub pair: f64,
}

/// The virtuals of `J_kj` that are made, ascending: those of its rows and of its columns.
#[derive(Debug, Clone, PartialEq)]
pub struct KeptPair {
    pub j: usize,
    pub rows: Vec<usize>,
    pub cols: Vec<usize>,
}

/// The products of one fit with `G`, one row per aux function: those of the integrals, of
/// the coefficients and of the residual, the penalty in the window among it.
struct Factors {
    b: Array2<f64>,
    c: Array2<f64>,
    r: Array2<f64>,
}

/// Rows `from` of `x`, the first of them to row `to` of `out`.
fn put(out: &mut ArrayViewMut2<'_, f64>, to: usize, x: &Array2<f64>, from: Range<usize>) {
    out.slice_mut(s![to..to + from.len(), ..])
        .assign(&x.slice(s![from, ..]));
}

/// The estimated norms of the virtuals `cols` with one partner, those above the cut and
/// the largest.
type Estimate = (Vec<usize>, f64);

/// Everything the estimates read.
pub struct PairSketch<'a> {
    pub tiles: &'a FitTiles<'a>,
    /// Per occupied, its partners among the later ones and itself, ascending.
    pub later: &'a [Vec<usize>],
    /// Whether a virtual is in reach of a pair. The estimates of a pair sum over the virtuals
    /// in reach of one of its occupieds alone, `(k, k)` or `(j, j)`.
    pub near: &'a (dyn Fn((usize, usize), usize) -> bool + Sync),
    pub cut: SketchCut,
    /// The occupieds whose products with `G` are held at once.
    pub at_once: usize,
    /// Bytes for the fits read at once.
    pub room: usize,
}

/// Bytes of the products of one fit with `G`, for `naux` functions.
pub fn sketch_bytes(naux: usize) -> usize {
    3 * 8 * SKETCH * naux
}

const WHAT: &str = "local MP2 estimates of the integrals of the pairs";

impl PairSketch<'_> {
    fn dims(&self) -> &[usize] {
        self.tiles.inputs.shell_dims()
    }

    fn frame(&self, k: usize) -> &FitFrame {
        &self.tiles.fits.frames[k]
    }

    /// The first function of every shell, and their number.
    fn offsets(&self) -> Vec<usize> {
        let mut at = vec![0];
        at.extend(self.dims().iter().scan(0, |n, d| {
            *n += d;
            Some(*n)
        }));
        at
    }

    /// The shells of the domains of the occupieds `of`.
    fn covered(&self, of: &[usize]) -> Vec<usize> {
        let mut shells: Vec<usize> = of
            .iter()
            .flat_map(|&k| self.frame(k).domain.shells.iter().copied())
            .collect();
        shells.sort_unstable();
        shells.dedup();
        shells
    }

    /// The integrals of `k` on the shells `covered` and the virtuals of its fit.
    fn integrals(&self, k: usize, covered: &[usize]) -> Result<Array2<f64>, FerricError> {
        let cols = self.frame(k).cols.as_slice();
        let mut out = Array2::<f64>::zeros((functions(self.dims(), covered), cols.len()));
        self.tiles
            .inputs
            .integrals(k, (covered, cols), out.view_mut())?;
        Ok(out)
    }

    /// The rows of `G` for the virtuals of the fit of `k`, zero for those out of reach of `k`
    /// itself: which others the fit has follows from the partners of `k`, and so from the pair
    /// gate and from the number of ranks.
    fn gaussians_of(&self, k: usize) -> Array2<f64> {
        let cols = &self.frame(k).cols;
        let mut g = gaussians(cols);
        for (&a, mut g) in cols.iter().zip(g.rows_mut()) {
            if !(self.near)((k, k), a) {
                g.fill(0.0);
            }
        }
        g
    }

    fn factors(&self, k: usize, covered: &[usize], at: &[usize]) -> Result<Factors, FerricError> {
        let (dims, frame) = (self.dims(), self.frame(k));
        let zeros = || Array2::<f64>::zeros((at[dims.len()], SKETCH));
        let (mut b, mut c, mut r) = (zeros(), zeros(), zeros());
        let g = self.gaussians_of(k);
        // the integrals go before the fit comes
        let ints = self.integrals(k, covered)?.dot(&g);
        let mut row = 0;
        for &p in covered {
            put(&mut b.view_mut(), at[p], &ints, row..row + dims[p]);
            row += dims[p];
        }
        let fit = self.tiles.fits.get(k)?;
        let x = fit.x.dot(&g);
        for (&p, phi) in frame.domain.shells.iter().zip(&frame.phi) {
            let from = frame.first[p]..frame.first[p] + dims[p];
            if let Some(phi) = phi {
                let own = phi.dot(&x.slice(s![from.clone(), ..]));
                put(&mut r.view_mut(), at[p], &own, 0..dims[p]);
            }
            put(&mut c.view_mut(), at[p], &x, from);
        }
        for &p in &frame.rest {
            let from = frame.first[p];
            put(&mut r.view_mut(), at[p], &x, from..from + dims[p]);
        }
        Ok(Factors { b, c, r })
    }

    /// The rows of the `shells` of `of(partner)` for the `partners`, side by side.
    fn beside<'b>(
        &self,
        (shells, at): (&[usize], &[usize]),
        partners: &[usize],
        of: impl Fn(usize) -> &'b Array2<f64>,
    ) -> Array2<f64> {
        let dims = self.dims();
        let mut out = Array2::<f64>::zeros((functions(dims, shells), SKETCH * partners.len()));
        for (&m, mut out) in partners
            .iter()
            .zip(out.axis_chunks_iter_mut(Axis(1), SKETCH))
        {
            let mut row = 0;
            for &p in shells {
                put(&mut out, row, of(m), at[p]..at[p + 1]);
                row += dims[p];
            }
        }
        out
    }

    /// The estimates of the virtuals of `k` from the products `z` with `partners`.
    fn estimates(&self, k: usize, partners: &[usize], z: &Array2<f64>) -> Vec<Estimate> {
        let scale = self.tiles.scale.abs() / (SKETCH as f64).sqrt();
        let of = |(&m, z): (&usize, ArrayView2<'_, f64>)| {
            let (mut kept, mut most) = (Vec::new(), 0.0f64);
            for (&a, z) in self.frame(k).cols.iter().zip(z.rows()) {
                if !(self.near)((k.min(m), k.max(m)), a) {
                    continue;
                }
                let norm = scale * z.dot(&z).sqrt();
                most = most.max(norm);
                if norm > self.cut.row {
                    kept.push(a);
                }
            }
            (kept, most)
        };
        let z = z.axis_chunks_iter(Axis(1), SKETCH);
        partners.iter().zip(z).map(of).collect()
    }

    /// Bytes one occupied takes: its fit where that is not in memory, its integrals on the
    /// functions `covered`, and the products with those held at once.
    fn scratch_bytes(&self, k: usize, covered: &[usize]) -> usize {
        let (frame, FitTiles { inputs, fits, .. }) = (self.frame(k), self.tiles);
        let (n, rows) = (frame.cols.len(), functions(self.dims(), covered));
        let (fit, made) = match fits.tier() {
            Tier::Memory => (0, 0),
            _ => (fits.fit_bytes(k), fits.solve_bytes(*inputs, k)),
        };
        // a factor on the functions and the product, for all partners held at once
        let side = 8 * SKETCH * self.at_once.min(self.later.len());
        let (product, right) = (side * n, side * rows.max(frame.rows));
        let read = inputs.off_memory_bytes(&[k], n).1;
        let first = 8 * n * rows + read.max(product + right);
        first.max(2 * product + fit + made.max(right))
    }

    /// `J_kj G` of `k` with the partners `later`: the rows.
    fn rows(&self, fit: &OrbitalFit<'_>, later: &[usize], all: &Held, at: &[usize]) -> Array2<f64> {
        let (dims, frame) = (self.dims(), fit.frame);
        let shells = &frame.domain.shells;
        let mut right = self.beside((shells, at), later, |j| &all.of(j).b);
        for (&p, phi) in shells.iter().zip(&frame.phi) {
            if let Some(phi) = phi {
                let c = self.beside((&[p], at), later, |j| &all.of(j).c);
                let rows = frame.first[p]..frame.first[p] + dims[p];
                general_mat_mul(1.0, phi, &c, 1.0, &mut right.slice_mut(s![rows, ..]));
            }
        }
        let mut z = Array2::<f64>::zeros((frame.cols.len(), right.ncols()));
        let x = fit.x.slice(s![..frame.fitted, ..]);
        general_mat_mul(1.0, &x.t(), &right, 0.0, &mut z);
        let right = self.beside((&frame.rest, at), later, |j| &all.of(j).c);
        let x = fit.x.slice(s![frame.fitted.., ..]);
        general_mat_mul(1.0, &x.t(), &right, 1.0, &mut z);
        z
    }

    /// `J_kjᵀ G` of `m` with the partners `k` in `earlier`, the part of the integrals of `m`:
    /// `B_mᵀ c_k G`.
    fn of_integrals(
        &self,
        (m, earlier, covered): (usize, &[usize], &[usize]),
        all: &Held,
        at: &[usize],
    ) -> Result<Array2<f64>, FerricError> {
        let ints = self.integrals(m, covered)?;
        let right = self.beside((covered, at), earlier, |k| &all.of(k).c);
        Ok(ints.t().dot(&right))
    }

    /// Add the part of the fit of `m`, `c_mᵀ W_k G`, to `z` of [`PairSketch::of_integrals`]:
    /// the columns.
    fn add_columns(
        &self,
        fit: &OrbitalFit<'_>,
        (earlier, z): (&[usize], &mut Array2<f64>),
        all: &Held,
        at: &[usize],
    ) {
        let frame = fit.frame;
        let right = self.beside((&frame.domain.shells, at), earlier, |k| &all.of(k).r);
        let x = fit.x.slice(s![..frame.fitted, ..]);
        general_mat_mul(1.0, &x.t(), &right, 1.0, z);
    }

    /// The estimates of `m` with those of its partners that `all` holds: the rows with the
    /// later ones, then the columns with the `earlier` ones.
    fn with_held(
        &self,
        (m, earlier, covered): (usize, &[usize], &[usize]),
        all: &Held,
        at: &[usize],
    ) -> Result<[Vec<(usize, Estimate)>; 2], FerricError> {
        let held = |of: &[usize]| -> Vec<usize> {
            let of = of.iter().copied();
            of.filter(|j| all.block.contains(j)).collect()
        };
        let (later, earlier) = (held(&self.later[m]), held(earlier));
        if later.is_empty() && earlier.is_empty() {
            return Ok([Vec::new(), Vec::new()]);
        }
        let mut z = match earlier.is_empty() {
            true => None,
            false => Some(self.of_integrals((m, &earlier, covered), all, at)?),
        };
        let fit = self.tiles.fits.get(m)?;
        if let Some(z) = &mut z {
            self.add_columns(&fit, (&earlier, z), all, at);
        }
        let columns = z.map_or(Vec::new(), |z| self.estimates(m, &earlier, &z));
        let rows = match later.is_empty() {
            true => Vec::new(),
            false => self.estimates(m, &later, &self.rows(&fit, &later, all, at)),
        };
        let with = |js: Vec<usize>, of: Vec<Estimate>| js.into_iter().zip(of).collect();
        Ok([with(later, rows), with(earlier, columns)])
    }

    /// The virtuals of every pair `(k, j)`, `j` in `later[k]`, that is made, and the most
    /// bytes that finding them took.
    pub fn kept(&self) -> Result<(Vec<Vec<KeptPair>>, usize), FerricError> {
        let no = self.later.len();
        let at = self.offsets();
        let mut earlier = vec![Vec::new(); no];
        for (k, later) in self.later.iter().enumerate() {
            let others = later.iter().filter(|&&j| j != k);
            others.for_each(|&j| earlier[j].push(k));
        }
        // the functions of `j` that the fits of its earlier partners and its own have
        let covered = |j: usize| match self.frame(j).cols.is_empty() {
            true => Vec::new(),
            false => self.covered(&[earlier[j].as_slice(), &[j]].concat()),
        };
        let covered: Vec<Vec<usize>> = (0..no).map(covered).collect();
        let one = (0..no).map(|k| self.scratch_bytes(k, &covered[k])).max();
        let width = WorkerWidth::beside(one.unwrap_or(0), 0, self.room);
        let at_once = self.at_once.clamp(1, no.max(1));
        let held = at_once * sketch_bytes(at[self.dims().len()]);
        let _charge = (
            ferric_mo::ov_store::charge_mo_side_soft(WHAT, held),
            width.charge_soft(WHAT, no),
        );
        let empty = |k: usize| {
            let pair = |&j: &usize| {
                let (rows, cols) = (Vec::new(), Vec::new());
                (KeptPair { j, rows, cols }, 0.0f64)
            };
            self.later[k].iter().map(pair).collect()
        };
        let mut kept: Vec<Vec<(KeptPair, f64)>> = (0..no).map(empty).collect();
        for first in (0..no).step_by(at_once) {
            let block = first..(first + at_once).min(no);
            let mut of = Vec::with_capacity(block.len());
            let one = |_: &mut (), r: usize| self.factors(first + r, &covered[first + r], &at);
            Exec::kernel().try_tiles(WHAT, block.len(), width, || (), one, |_, f| of.push(f))?;
            let all = Held { block, of };
            let one =
                |_: &mut (), m: usize| self.with_held((m, &earlier[m], &covered[m]), &all, &at);
            Exec::kernel().try_tiles(
                WHAT,
                no,
                width,
                || (),
                one,
                |m, [rows, columns]| {
                    for (j, (rows, largest)) in rows {
                        note(&mut kept[m], j, largest).rows = rows;
                    }
                    for (k, (cols, largest)) in columns {
                        note(&mut kept[k], m, largest).cols = cols;
                    }
                },
            )?;
        }
        let workers = width.live_workers(WHAT, no);
        Ok((self.made(kept), held + width.bytes_at(workers)))
    }

    /// The virtuals in reach of the pair `kj`, which the fit of its occupied `k` has all.
    fn in_reach(&self, k: usize, kj: (usize, usize)) -> Vec<usize> {
        let cols = self.frame(k).cols.iter().copied();
        cols.filter(|&a| (self.near)(kj, a)).collect()
    }

    /// The pairs with an estimate that reaches the cut. A large row can lie on many small
    /// columns, none of which is above the cut for one: such a pair is made on every column
    /// in reach, and one of large columns on every row.
    fn made(&self, kept: Vec<Vec<(KeptPair, f64)>>) -> Vec<Vec<KeptPair>> {
        let of = |(k, row): (usize, Vec<(KeptPair, f64)>)| {
            let large = row.into_iter().filter(|(_, most)| *most >= self.cut.pair);
            let pair = |(mut pair, _): (KeptPair, f64)| {
                if pair.j == k {
                    // J_kk is symmetric
                    pair.cols = pair.rows.clone();
                }
                if pair.rows.is_empty() {
                    pair.rows = self.in_reach(k, (k, pair.j));
                }
                if pair.cols.is_empty() {
                    pair.cols = self.in_reach(pair.j, (k, pair.j));
                }
                pair
            };
            large.map(pair).collect()
        };
        kept.into_iter().enumerate().map(of).collect()
    }
}

/// The products with `G` of the occupieds `block`.
struct Held {
    block: Range<usize>,
    of: Vec<Factors>,
}

impl Held {
    fn of(&self, k: usize) -> &Factors {
        &self.of[k - self.block.start]
    }
}

/// The pair with `j` in `row`, whose largest estimate now is at least `largest`.
fn note(row: &mut [(KeptPair, f64)], j: usize, largest: f64) -> &mut KeptPair {
    let p = row.partition_point(|(pair, _)| pair.j < j);
    let (pair, most) = &mut row[p];
    *most = most.max(largest);
    pair
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lmp2_amplitude::{checked_vvhv, localized_spaces, shell_points};
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ferric_integrals::threeindex::{coulomb_metric_2c, eri3_tensor};
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    /// Butane / 6-31G / cc-pVDZ-RI, carbon cores frozen, with fits of 5 Bohr.
    struct Butane {
        no: usize,
        nv: usize,
        dims: Vec<usize>,
        offsets: Vec<usize>,
        v: Array2<f64>,
        b: Array2<f64>,
        domains: Vec<FitDomain>,
    }

    fn butane() -> Butane {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/alkane_4.xyz"
        );
        let mol = Molecule::load_xyz(path).unwrap();
        let basis = ferric_core::basis::bundled("6-31g").unwrap();
        let obs = PreparedBasis::new(&mol, &basis).unwrap();
        let aux = ferric_core::basis::bundled("cc-pvdz-ri").unwrap();
        let aux = PreparedBasis::new(&mol, &aux).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let (ctx, cfg) = (ParallelContext::default(), RhfConfig::default());
        let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
        let (vvhv, _) = checked_vvhv(&mol, &obs, &basis, &rhf, "test").unwrap();
        let spaces = localized_spaces(&mol, &obs, &rhf, 4, &vvhv).unwrap();
        let ao = eri3_tensor(op, &obs, &aux).unwrap();
        let v = coulomb_metric_2c(op, &aux).unwrap();
        let (no, nv) = (spaces.no, spaces.nv);
        let mut b = Array2::<f64>::zeros((v.nrows(), no * nv));
        for i in 0..no {
            let half = ao.map_axis(Axis(1), |x| x.dot(&spaces.c_locc.column(i)));
            b.slice_mut(s![.., i * nv..(i + 1) * nv])
                .assign(&half.dot(&spaces.c_vloc));
        }
        let centre = |i: usize| [0, 1, 2].map(|x| spaces.occ_centers[(i, x)]);
        let centres: Vec<[f64; 3]> = (0..no).map(centre).collect();
        let window = FitWindow::around(5.0);
        Butane {
            no,
            nv,
            dims: aux.shell_dims().to_vec(),
            offsets: aux.shell_offsets().to_vec(),
            v,
            b,
            domains: fit_domains(&centres, &shell_points(&mol, &aux), window),
        }
    }

    impl Butane {
        fn inputs(&self) -> DenseInputs<'_> {
            DenseInputs {
                dims: &self.dims,
                offsets: &self.offsets,
                v: self.v.view(),
                b: self.b.view(),
                nv: self.nv,
            }
        }

        fn fits(&self) -> FitStore<'_> {
            let all: Vec<usize> = (0..self.nv).collect();
            let frame = |(k, d): (usize, &FitDomain)| {
                let rest = |p: &usize| !d.shells.contains(p);
                let rest = (0..self.dims.len()).filter(rest).collect();
                FitFrame::new(&self.inputs(), k, d.clone(), all.clone(), rest).unwrap()
            };
            let frames: Vec<FitFrame> = self.domains.iter().enumerate().map(frame).collect();
            assert!(frames.iter().any(|f| f.phi.iter().any(Option::is_some)));
            assert!(frames.iter().any(|f| !f.rest.is_empty()));
            FitStore::new(self.inputs(), frames, Tier::Memory, usize::MAX).unwrap()
        }

        fn later(&self) -> Vec<Vec<usize>> {
            (0..self.no).map(|k| (k..self.no).collect()).collect()
        }
    }

    fn norms(x: &Array2<f64>, axis: usize) -> Vec<f64> {
        let of = x.map_axis(Axis(1 - axis), |x| x.dot(&x).sqrt());
        of.to_vec()
    }

    const CUT: SketchCut = SketchCut {
        row: 5e-3,
        pair: 2e-2,
    };

    /// The norm of the largest row or column that `kept` leaves out, over the cut.
    fn largest_left_out(tiles: &FitTiles<'_>, kept: &[Vec<KeptPair>], nv: usize) -> f64 {
        let all: Vec<usize> = (0..nv).collect();
        let mut most = 0.0f64;
        for k in 0..kept.len() {
            for j in k..kept.len() {
                let x = tiles.row(k, j..j + 1, (&all, &all)).unwrap();
                let (rows, cols) = (norms(&x, 0), norms(&x, 1));
                let of = |n: &[f64], has: &[usize], cut: f64| {
                    let left = (0..nv).filter(|a| !has.contains(a)).map(|a| n[a] / cut);
                    left.fold(0.0, f64::max)
                };
                most = most.max(match kept[k].iter().find(|p| p.j == j) {
                    None => of(&rows, &[], CUT.pair).max(of(&cols, &[], CUT.pair)),
                    Some(p) => of(&rows, &p.rows, CUT.row).max(of(&cols, &p.cols, CUT.row)),
                });
            }
        }
        most
    }

    /// The products of the two factors are those of the integrals with `G`, and the lists
    /// made from them leave out no row that matters: a true norm far above the cut has a
    /// chance of about 1e-9 or less. A list that lacks one such row is caught.
    #[test]
    fn the_estimates_are_those_of_the_integrals_of_a_molecule() {
        let c = butane();
        let (inputs, fits, later) = (c.inputs(), c.fits(), c.later());
        let tiles = FitTiles {
            inputs: &inputs,
            fits: &fits,
            scale: -2.0,
        };
        let sketch = |at_once| PairSketch {
            tiles: &tiles,
            later: &later,
            near: &|_, _| true,
            cut: CUT,
            at_once,
            room: usize::MAX,
        };
        let all: Vec<usize> = (0..c.nv).collect();
        let (g, every) = (gaussians(&all), sketch(c.no));
        // all rows share a `G`, so their mean scatters with it: take 64 of them
        const SETS: usize = 64;
        let many = Array2::from_shape_fn((c.nv, SETS), |(a, s)| a + s * c.nv);
        let many: Vec<Array2<f64>> = many
            .columns()
            .into_iter()
            .map(|s| gaussians(&s.to_vec()))
            .collect();
        let many =
            ndarray::concatenate(Axis(1), &many.iter().map(|g| g.view()).collect::<Vec<_>>())
                .unwrap();
        let at = every.offsets();
        let shells: Vec<usize> = (0..c.dims.len()).collect();
        let of = (0..c.no).map(|k| every.factors(k, &shells, &at).unwrap());
        let held = Held {
            block: 0..c.no,
            of: of.collect(),
        };
        let (mut off, mut sum, mut n) = (0.0f64, 0.0, 0.0);
        for k in 0..c.no {
            let fit = fits.get(k).unwrap();
            let z = every.rows(&fit, &later[k], &held, &at);
            for &j in &later[k] {
                let x = tiles.row(k, j..j + 1, (&all, &all)).unwrap();
                let w = SKETCH * (j - k);
                let rows = &z.slice(s![.., w..w + SKETCH]) * tiles.scale - x.dot(&g);
                let fit = fits.get(j).unwrap();
                let mut z = every.of_integrals((j, &[k], &shells), &held, &at).unwrap();
                every.add_columns(&fit, (&[k], &mut z), &held, &at);
                let cols = z * tiles.scale - x.t().dot(&g);
                let most = |x: &Array2<f64>| x.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                off = off.max(most(&rows)).max(most(&cols));
                let true_norms = norms(&x, 0);
                for (z, x) in norms(&x.dot(&many), 0).iter().zip(&true_norms) {
                    sum += (z / x).powi(2) / many.ncols() as f64;
                    n += 1.0;
                }
            }
        }
        assert!(off < 1e-12, "{off:.1e}");
        eprintln!("mean ratio {:.4}", sum / n);
        assert!((sum / n - 1.0).abs() < 0.05, "mean ratio {}", sum / n);

        let (mut kept, bytes) = every.kept().unwrap();
        assert!(bytes > 0);
        for at_once in [1, 4] {
            assert_eq!(sketch(at_once).kept().unwrap().0, kept, "{at_once} at once");
        }
        let rows: usize = kept.iter().flatten().map(|p| p.rows.len()).sum();
        let whole = c.no * (c.no + 1) / 2 * c.nv;
        assert!(rows > 0 && rows < whole / 10 * 9, "{rows} of {whole}");
        let left = largest_left_out(&tiles, &kept, c.nv);
        eprintln!("{rows} of {whole} rows made, the largest left out {left:.2} cuts");
        assert!(left < 8.0, "{left}");
        let pair = &mut kept[2][0];
        let own = tiles.row(2, 2..3, (&all, &all)).unwrap();
        let n = norms(&own, 0);
        let largest = (0..c.nv).max_by(|&a, &b| n[a].total_cmp(&n[b])).unwrap();
        pair.rows.retain(|&a| a != largest);
        let caught = largest_left_out(&tiles, &kept, c.nv);
        assert!(caught > 5.0 * 8.0, "{caught}");
    }

    /// One large row whose columns are all below the cut: the pair is made on all of them,
    /// and so is its mirror image.
    #[test]
    fn a_large_row_on_small_columns_is_made() {
        const NV: usize = 400;
        // J_01 = b_0 b_1ᵀ: 8.75 cuts in one row, 0.44 cuts in each column
        let (one, each) = (8.75, 1.0 / (NV as f64).sqrt());
        let of = |occ: usize, a: usize, large: usize| match (occ == large, a) {
            (true, 7) => one,
            (true, _) => 0.0,
            (false, _) => each,
        };
        for large in [0, 1] {
            let b = Array2::from_shape_fn((1, 2 * NV), |(_, x)| of(x / NV, x % NV, large));
            let v = Array2::eye(1);
            let inputs = DenseInputs {
                dims: &[1],
                offsets: &[0],
                v: v.view(),
                b: b.view(),
                nv: NV,
            };
            let domain = || FitDomain {
                shells: vec![0],
                u: vec![0.0],
            };
            let frame =
                |k| FitFrame::new(&inputs, k, domain(), (0..NV).collect(), Vec::new()).unwrap();
            let frames = (0..2).map(frame).collect();
            let fits = FitStore::new(inputs, frames, Tier::Memory, usize::MAX).unwrap();
            let sketch = PairSketch {
                tiles: &FitTiles {
                    inputs: &inputs,
                    fits: &fits,
                    scale: 1.0,
                },
                later: &[vec![1], Vec::new()],
                near: &|_, a| a != 9,
                cut: SketchCut {
                    row: 1.0,
                    pair: 4.0,
                },
                at_once: 2,
                room: usize::MAX,
            };
            let (kept, _) = sketch.kept().unwrap();
            let all: Vec<usize> = (0..NV).filter(|&a| a != 9).collect();
            let (rows, cols) = match large {
                0 => (vec![7], all),
                _ => (all, vec![7]),
            };
            assert_eq!(kept[0], [KeptPair { j: 1, rows, cols }]);
        }
    }

    /// The numbers follow the index of the virtual alone, and are those of the normal
    /// distribution.
    #[test]
    fn the_gaussians_follow_the_index() {
        let all: Vec<usize> = (0..4000).collect();
        let g = gaussians(&all);
        let some = gaussians(&[17, 3]);
        assert_eq!(some.row(0), g.row(17));
        assert_eq!(some.row(1), g.row(3));
        let mean = |p: i32| g.iter().map(|x| x.powi(p)).sum::<f64>() / g.len() as f64;
        let [m1, m2, m4] = [1, 2, 4].map(mean);
        // three standard errors of 32000 numbers
        assert!(m1.abs() < 0.017, "{m1}");
        assert!((m2 - 1.0).abs() < 0.024, "{m2}");
        assert!((m4 - 3.0).abs() < 0.17, "{m4}");
    }
}
