//! The robust local fit of the three-index integrals, one per occupied orbital.
//! Derivation: `book/src/13-local-mp2/08-robust-local-fit.md`.
//!
//! Occupied `i` is fitted on the aux shells near it. Within the inner radius of
//! the [`FitWindow`] a shell counts whole (`u = 0`), from the outer one on it is
//! absent (`u = 1`), and between the two a penalty `u/(1−u) V_PP` on its own
//! coefficients fades it out. With `V_0` the shell-diagonal blocks of the metric
//! and `g² = 1 − u`,
//!
//! `c_i = g (g V g + u V_0)⁻¹ g B_i`   on the domain `D_i` (`u < 1`),
//!
//! and the residual `R_i = B_i − V c_i` is 0 on the whole shells and
//! `Φ_i c_i = u/(1−u) V_0 c_i` in the window. The integrals, correct to second
//! order in the errors of both fits, are
//!
//! `J_ij = Σ_{D_i} c_iᵀ (B_j + Φ_i c_j) + Σ_{D_j ∖ D_i} R_iᵀ c_j`.
//!
//! `R_i` outside `D_i` is therefore the only residual that is ever computed.

use crate::column_file::{ColumnFile, Pass, Wanted};
use crate::cutoff::smoothstep;
use crate::occupied_weights::{Copies, TileSource, LARGEST_BLOCK};
use ferric_core::exec::{Exec, WorkerWidth};
use ferric_core::linalg::CholeskyFactor;
use ferric_core::FerricError;
use ferric_tensors::store::{RaggedStore, StoreWant, Tier};
use ndarray::linalg::general_mat_mul;
use ndarray::{
    s, Array2, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis, CowArray, Ix2,
};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

pub mod sketch;

/// The outer radius of the default window over the inner one.
pub const FIT_WINDOW: f64 = 1.3;

/// Right-hand sides solved at once. A constant, so the bits of the coefficients
/// follow the shape alone.
const SOLVE_COLUMNS: usize = 64;

/// The residual is made in blocks of the shells with the same index over this. With
/// the blocks of columns it makes a part of a fit equal to the whole one to the bit.
const RESIDUAL_SHELLS: usize = 16;

/// The distances (Bohr) between which an aux function fades out of a fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitWindow {
    pub inner: f64,
    pub outer: f64,
}

impl FitWindow {
    /// Whole up to `radius`, absent from [`FIT_WINDOW`] times that on.
    pub fn around(radius: f64) -> Self {
        Self {
            inner: radius,
            outer: FIT_WINDOW * radius,
        }
    }

    /// `u` at the distance `r`: 0 up to the inner radius, 1 from the outer one on,
    /// the square of the smoothstep between.
    pub fn penalty(&self, r: f64) -> f64 {
        if r <= self.inner {
            return 0.0;
        }
        if r >= self.outer {
            return 1.0;
        }
        smoothstep((r - self.inner) / (self.outer - self.inner)).powi(2)
    }
}

/// The aux shells of one occupied's fit.
#[derive(Debug, Clone, PartialEq)]
pub struct FitDomain {
    /// The shells with `u < 1`, ascending.
    pub shells: Vec<usize>,
    /// Their `u`.
    pub u: Vec<f64>,
}

impl FitDomain {
    /// The domain of the occupied at `centre` among the shells at `points` (Bohr).
    pub fn new(centre: [f64; 3], points: &[[f64; 3]], window: FitWindow) -> Self {
        let u = |p: &[f64; 3]| {
            let d2: f64 = p.iter().zip(&centre).map(|(x, c)| (x - c).powi(2)).sum();
            window.penalty(d2.sqrt())
        };
        let (shells, u) = points
            .iter()
            .map(u)
            .enumerate()
            .filter(|&(_, u)| u < 1.0)
            .unzip();
        Self { shells, u }
    }
}

/// [`FitDomain::new`] of every occupied at `centres`.
pub fn fit_domains(centres: &[[f64; 3]], points: &[[f64; 3]], window: FitWindow) -> Vec<FitDomain> {
    let of = |&c: &[f64; 3]| FitDomain::new(c, points, window);
    centres.iter().map(of).collect()
}

/// Where a fit reads the metric and the integrals. Rows are the functions of the
/// shells, in order.
pub trait FitInputs: Sync {
    /// Functions of every aux shell.
    fn shell_dims(&self) -> &[usize];
    /// `V[p, q]` over the functions of the shells `p` and `q`.
    fn metric(&self, p: &[usize], q: &[usize]) -> Result<Array2<f64>, FerricError>;
    /// `B_k[p, cols]` of occupied `k` over the functions of the shells `p` and the
    /// virtuals `cols`, written to `out`, which is zero; a virtual it has no integrals
    /// for stays a zero column.
    fn integrals(
        &self,
        k: usize,
        on: (&[usize], &[usize]),
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError>;

    /// The same integrals of the `occupieds` from `copies` with the columns in the
    /// order of `virtuals`; `None` where there are none.
    fn gathered(
        &self,
        _occupieds: &[usize],
        _virtuals: &[usize],
        _copies: Copies,
    ) -> Result<Option<Box<dyn FitInputs + '_>>, FerricError> {
        Ok(None)
    }

    /// Bytes of [`FitInputs::gathered`] of `occupieds` occupieds on `n` virtuals.
    fn gathered_bytes(&self, _occupieds: usize, _n: usize, _copies: Copies) -> usize {
        0
    }

    /// Bytes of [`FitInputs::gathered`] of these `occupieds` on `n` virtuals from
    /// [`Copies::OffMemory`]: of the copies, and with what they are read through.
    fn off_memory_bytes(&self, _occupieds: &[usize], _n: usize) -> (usize, usize) {
        (0, 0)
    }
}

/// Functions of the shells `of`.
fn functions(dims: &[usize], of: &[usize]) -> usize {
    of.iter().map(|&p| dims[p]).sum()
}

/// How the fit of one occupied is laid out: its coefficients on the domain, then
/// its residual on the shells its partners have and it has not. One row per
/// function, one column per virtual.
#[derive(Debug, Clone)]
pub struct FitFrame {
    k: usize,
    pub domain: FitDomain,
    rest: Vec<usize>,
    /// The virtuals of the columns, ascending.
    cols: Vec<usize>,
    /// The first row of each global shell; `usize::MAX` for those not listed.
    first: Vec<usize>,
    /// Rows of the domain, and of both parts.
    fitted: usize,
    rows: usize,
    /// `u/(1−u) V_PP` of the shells of the window, `None` for the whole ones.
    phi: Vec<Option<Array2<f64>>>,
}

impl FitFrame {
    /// The fit of occupied `k` on `domain` for the virtuals `cols`, with its
    /// residual on the shells `rest`, which must not be in the domain.
    pub fn new(
        inputs: &dyn FitInputs,
        k: usize,
        domain: FitDomain,
        cols: Vec<usize>,
        rest: Vec<usize>,
    ) -> Result<Self, FerricError> {
        if domain.shells.is_empty() {
            return Err(FerricError::General(format!(
                "local fit: no aux function lies near occupied {k}; raise the fit radius"
            )));
        }
        let dims = inputs.shell_dims();
        let mut first = vec![usize::MAX; dims.len()];
        let mut rows = 0;
        for &p in domain.shells.iter().chain(&rest) {
            assert_eq!(first[p], usize::MAX, "a shell is listed twice");
            first[p] = rows;
            rows += dims[p];
        }
        let phi = domain
            .shells
            .iter()
            .zip(&domain.u)
            .map(|(&p, &u)| {
                let v = (u > 0.0).then(|| inputs.metric(&[p], &[p])).transpose()?;
                Ok(v.map(|v| v * (u / (1.0 - u))))
            })
            .collect::<Result<_, FerricError>>()?;
        Ok(Self {
            k,
            fitted: functions(dims, &domain.shells),
            domain,
            rest,
            cols,
            first,
            rows,
            phi,
        })
    }

    /// The place of an occupied that has no fit here.
    pub fn absent(k: usize) -> Self {
        Self {
            k,
            domain: FitDomain {
                shells: Vec::new(),
                u: Vec::new(),
            },
            rest: Vec::new(),
            cols: Vec::new(),
            first: Vec::new(),
            fitted: 0,
            rows: 0,
            phi: Vec::new(),
        }
    }

    /// Elements of the fit.
    pub fn elements(&self) -> usize {
        self.rows * self.cols.len()
    }

    /// Whether shell `p` is in the domain.
    fn fits(&self, p: usize) -> bool {
        self.first[p] < self.fitted
    }

    /// This fit on those of the `virtuals` it has, in that order, with the residual of
    /// what the shells `covered` need.
    fn part(&self, dims: &[usize], virtuals: &[usize], covered: &[bool]) -> Self {
        let has = positions(&self.cols, virtuals);
        let kept = virtuals.iter().zip(has).filter(|&(_, at)| at != usize::MAX);
        let cols = kept.map(|(&a, _)| a).collect();
        let read = |block: &&[usize]| block.iter().any(|&p| covered[p]);
        let rest: Vec<usize> = residual_blocks(&self.rest)
            .filter(read)
            .flatten()
            .copied()
            .collect();
        let mut first = vec![usize::MAX; self.first.len()];
        let mut rows = 0;
        for &p in self.domain.shells.iter().chain(&rest) {
            first[p] = rows;
            rows += dims[p];
        }
        Self {
            rest,
            cols,
            first,
            rows,
            ..self.clone()
        }
    }

    /// The coefficients and the residual into `out`, [`FitFrame::elements`] long.
    pub fn fit(&self, inputs: &dyn FitInputs, out: &mut [f64]) -> Result<(), FerricError> {
        self.fit_part(inputs, self, out)
    }

    /// The elements of `part`, one of [`FitFrame::part`], with the bits of
    /// [`FitFrame::fit`]: whole blocks of columns are solved, and whole blocks of
    /// shells made, wherever the part has some of them.
    fn fit_part(
        &self,
        inputs: &dyn FitInputs,
        part: &Self,
        out: &mut [f64],
    ) -> Result<(), FerricError> {
        if part.elements() == 0 {
            return Ok(());
        }
        let (dims, shells) = (inputs.shell_dims(), &self.domain.shells);
        let mut out = ArrayViewMut2::from_shape((part.rows, part.cols.len()), out)
            .map_err(|e| FerricError::General(format!("local fit of occupied {}: {e}", self.k)))?;
        let at = positions(&part.cols, &self.cols);
        let blocks = self
            .cols
            .chunks(SOLVE_COLUMNS)
            .zip(at.chunks(SOLVE_COLUMNS));
        let blocks: Vec<_> = blocks
            .filter(|(_, at)| at.iter().any(|&c| c != usize::MAX))
            .collect();
        let read: Vec<usize> = blocks.iter().flat_map(|(b, _)| b.iter().copied()).collect();
        let near = inputs.gathered(&[self.k], &read, Copies::OffMemory)?;
        let solver = Solver::new(inputs.metric(shells, shells)?, dims, &self.domain, self.k)?;
        let inputs = near.as_deref().unwrap_or(inputs);
        for (cols, at) in blocks {
            let from: Vec<usize> = (0..cols.len()).filter(|&c| at[c] != usize::MAX).collect();
            let mut put = |first: usize, x: &Array2<f64>| {
                for (r, x) in x.rows().into_iter().enumerate() {
                    let mut out = out.row_mut(first + r);
                    from.iter().for_each(|&c| out[at[c]] = x[c]);
                }
            };
            let mut c = Array2::<f64>::zeros((self.fitted, cols.len()));
            inputs.integrals(self.k, (shells, cols), c.view_mut())?;
            solver.solve(&mut c)?;
            put(0, &c);
            for block in residual_blocks(&part.rest) {
                let mut r = Array2::<f64>::zeros((functions(dims, block), cols.len()));
                inputs.integrals(self.k, (block, cols), r.view_mut())?;
                general_mat_mul(-1.0, &inputs.metric(block, shells)?, &c, 1.0, &mut r);
                put(part.first[block[0]], &r);
            }
        }
        Ok(())
    }

    /// Bytes [`FitFrame::fit`] holds at most beside `out`: the factor of the metric and
    /// one block of columns of the coefficients and of the residual, with the metric of
    /// the latter.
    pub fn scratch_bytes(&self, dims: &[usize]) -> usize {
        self.solve_scratch_bytes(dims, self.cols.len())
    }

    /// [`FitFrame::scratch_bytes`] of a part of a fit with `columns` columns, which are
    /// solved in whole blocks.
    fn solve_scratch_bytes(&self, dims: &[usize], columns: usize) -> usize {
        let cols = columns.min(SOLVE_COLUMNS);
        let block = residual_blocks(&self.rest)
            .map(|b| functions(dims, b))
            .max();
        solve_bytes(self.fitted, block.unwrap_or(0), cols)
    }
}

/// Bytes that making a fit of occupied `k` takes beside it, `scratch` of them for the
/// solve: first its three-index integrals are read, then they are held.
fn made_bytes(inputs: &dyn FitInputs, (k, columns): (usize, usize), scratch: usize) -> usize {
    let (held, read) = inputs.off_memory_bytes(&[k], columns);
    read.max(held + scratch)
}

/// An error of the scratch disk as one: the fits can then be made without it. No room in
/// the memory budget is none.
fn of_the_disk(e: FerricError) -> FerricError {
    match e {
        FerricError::General(e) => FerricError::Io(std::io::Error::other(e)),
        e => e,
    }
}

/// [`FitFrame::scratch_bytes`] of a domain of `fitted` functions.
fn solve_bytes(fitted: usize, block: usize, cols: usize) -> usize {
    8 * (fitted * (fitted + cols) + block * (fitted + cols))
}

/// Bytes the integrals of the pair of `i` and its partner `j` take at most on `n`
/// virtuals where no fit is kept, its square among them: the two fits, and then one
/// solve or the products. `later`: the shells of all partners of `i`.
pub fn least_pair_bytes(
    dims: &[usize],
    (i, j): (&FitDomain, &FitDomain),
    later: &[usize],
    n: usize,
) -> usize {
    let own = functions(dims, &i.shells);
    let absent = |of: &FitDomain, p: &usize| of.shells.binary_search(p).is_err();
    let rest: Vec<usize> = later.iter().copied().filter(|p| absent(i, p)).collect();
    let read = |b: &&[usize]| b.iter().any(|p| !absent(j, p));
    let blocks = residual_blocks(&rest)
        .filter(read)
        .map(|b| functions(dims, b));
    let (rest, block) = blocks.fold((0, 0), |(sum, most), b| (sum + b, most.max(b)));
    let other = functions(dims, &j.shells);
    let fits = 8 * n * (own + rest + other);
    let cols = n.min(SOLVE_COLUMNS);
    let solve = solve_bytes(own, block, cols).max(solve_bytes(other, 0, cols));
    fits + solve.max(product_bytes(dims, own.max(other), (1, n), false))
}

/// The shells of a residual in the blocks that are made at once.
fn residual_blocks(rest: &[usize]) -> impl Iterator<Item = &[usize]> {
    rest.chunk_by(|p, q| p / RESIDUAL_SHELLS == q / RESIDUAL_SHELLS)
}

/// The fit of one occupied.
#[derive(Debug, Clone)]
pub struct OrbitalFit<'a> {
    frame: &'a FitFrame,
    x: CowArray<'a, f64, Ix2>,
}

impl OrbitalFit<'_> {
    /// The coefficients on the functions of the domain (rows, in the order of its
    /// shells) for every column of the fit.
    pub fn coefficients(&self) -> ArrayView2<'_, f64> {
        self.x.slice(s![..self.frame.fitted, ..])
    }

    /// The rows of shell `p`, which is listed.
    fn shell(&self, dims: &[usize], p: usize) -> ArrayView2<'_, f64> {
        let first = self.frame.first[p];
        self.x.slice(s![first..first + dims[p], ..])
    }

    /// The coefficients in the columns `at`, in place where those are one run.
    fn fitted(&self, dims: &[usize], at: &[usize]) -> CowArray<'_, f64, Ix2> {
        match column_runs(at).as_slice() {
            &[(0, from, n)] if n == at.len() => {
                self.x.slice(s![..self.frame.fitted, from..from + n]).into()
            }
            _ => self.gather(dims, &self.frame.domain.shells, at).into(),
        }
    }

    /// The rows of the shells `of` (all listed) and the columns `at`; a column
    /// `usize::MAX` is zero.
    fn gather(&self, dims: &[usize], of: &[usize], at: &[usize]) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((functions(dims, of), at.len()));
        let runs = column_runs(at);
        let rows = of.iter().flat_map(|&p| {
            let first = self.frame.first[p];
            assert_ne!(first, usize::MAX, "shell {p} is not in the fit");
            first..first + dims[p]
        });
        for (out, row) in out.rows_mut().into_iter().zip(rows) {
            copy_runs(&runs, self.x.row(row), out);
        }
        out
    }
}

/// The columns `at` that are not `usize::MAX`, as runs `(position, column, length)`.
pub(crate) fn column_runs(at: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (to, &from) in at.iter().enumerate().filter(|&(_, &c)| c != usize::MAX) {
        match runs.last_mut() {
            Some((t, f, n)) if *t + *n == to && *f + *n == from => *n += 1,
            _ => runs.push((to, from, 1)),
        }
    }
    runs
}

/// Copy the [`column_runs`] of one row.
pub(crate) fn copy_runs(
    runs: &[(usize, usize, usize)],
    from: ArrayView1<'_, f64>,
    mut to: ArrayViewMut1<'_, f64>,
) {
    match (from.as_slice(), to.as_slice_mut()) {
        (Some(from), Some(to)) => {
            for &(t, f, n) in runs {
                match n {
                    1 => to[t] = from[f],
                    _ => to[t..t + n].copy_from_slice(&from[f..f + n]),
                }
            }
        }
        _ => {
            for &(t, f, n) in runs {
                to.slice_mut(s![t..t + n]).assign(&from.slice(s![f..f + n]));
            }
        }
    }
}

/// Per aux shell, the largest norm over the virtuals of what a fit has there.
#[derive(Debug, Clone)]
pub struct FitNorms {
    /// The coefficients: 0 off the domain.
    c: Vec<f64>,
    /// The residual: 0 on the domain.
    r: Vec<f64>,
    /// `‖Φ‖` of the shells of the window.
    phi: Vec<f64>,
}

/// The largest norm of a column of `x`.
pub(crate) fn largest_column(x: ArrayView2<'_, f64>) -> f64 {
    let mut sum = vec![0.0f64; x.ncols()];
    for row in x.rows() {
        sum.iter_mut().zip(row).for_each(|(s, x)| *s += x * x);
    }
    sum.into_iter().fold(0.0, f64::max).sqrt()
}

impl FitNorms {
    /// The norms of `fit` with shells of `dims` functions.
    pub fn new(dims: &[usize], fit: &OrbitalFit<'_>) -> Self {
        let zeros = || vec![0.0; dims.len()];
        let (mut c, mut r, mut phi) = (zeros(), zeros(), zeros());
        let f = fit.frame;
        for (&p, v) in f.domain.shells.iter().zip(&f.phi) {
            c[p] = largest_column(fit.shell(dims, p));
            phi[p] = v
                .as_ref()
                .map_or(0.0, |v| v.iter().map(|x| x * x).sum::<f64>().sqrt());
        }
        for &p in &f.rest {
            r[p] = largest_column(fit.shell(dims, p));
        }
        Self { c, r, phi }
    }

    /// At least every `|J_ij[a, b]|` that [`partner_integrals`] gives, shell by shell
    /// (book ch. 13, eq. lmp2-rlf-bound): `self` is the fit of `i`, `j` that of its
    /// partner, whose integrals have the norms `b_j`. The slack covers the rounding
    /// of both sides, which is relative to the same sum.
    pub fn bound(&self, j: &Self, b_j: &[f64]) -> f64 {
        let of = |p: usize| {
            let kept = match self.c[p] {
                0.0 => 0.0,
                c => c * (b_j[p] + self.phi[p] * j.c[p]),
            };
            kept + self.r[p] * j.c[p]
        };
        (0..self.c.len()).map(of).sum::<f64>() * (1.0 + 1e-9)
    }
}

/// `(k, part, out)`: [`FitFrame::fit_part`] of occupied `k`.
type Remake<'a> =
    Box<dyn Fn(usize, &FitFrame, &mut [f64]) -> Result<(), FerricError> + Send + Sync + 'a>;

/// Where the elements of the fits are.
enum Elements<'a> {
    /// In memory.
    Stored(RaggedStore<'static>),
    /// On scratch disk.
    File(ColumnFile),
    /// Made again whenever one is read, whole or a part of it.
    Made(Remake<'a>),
    /// In memory, one row per occupied: [`FitStore::picked`].
    Picked(Vec<Vec<f64>>),
}

/// The fits of all occupieds: in memory, on scratch disk or made again whenever
/// one is read. The same bits each way.
pub struct FitStore<'a> {
    frames: Arc<Vec<FitFrame>>,
    elements: Elements<'a>,
    /// How many fits are read or made at once.
    width: WorkerWidth,
    /// How many fits were made, whole or a part.
    solves: Arc<AtomicUsize>,
}

const FITS: &str = "local MP2 coefficients and residuals of the local fits";

impl<'a> FitStore<'a> {
    /// The plan entry of the fits of `frames`.
    pub fn want(frames: &[FitFrame]) -> StoreWant {
        let lens: Vec<usize> = frames.iter().map(FitFrame::elements).collect();
        RaggedStore::want(FITS, &lens, 1).recomputable()
    }

    /// The fits of `frames` at `tier`; `budget` bytes bound how many are solved at
    /// once. An error of the scratch disk is [`FerricError::Io`].
    pub fn new<I: FitInputs + Send + Clone + 'a>(
        inputs: I,
        frames: Vec<FitFrame>,
        tier: Tier,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let lens: Vec<usize> = frames.iter().map(FitFrame::elements).collect();
        let dims = inputs.shell_dims();
        let one = |f: &FitFrame| {
            let asked = (f.k, f.cols.len());
            made_bytes(&inputs, asked, f.scratch_bytes(dims)) + 8 * f.elements()
        };
        let one = frames.iter().map(one).max().unwrap_or(0);
        let width = WorkerWidth::beside(one, 0, budget);
        let frames = Arc::new(frames);
        let solves = Arc::new(AtomicUsize::new(0));
        if tier == Tier::Recompute {
            let of = Arc::clone(&frames);
            let count = Arc::clone(&solves);
            let remake = move |k: usize, part: &FitFrame, out: &mut [f64]| {
                count.fetch_add(usize::from(!out.is_empty()), Ordering::Relaxed);
                of[k].fit_part(&inputs, part, out)
            };
            return Ok(Self {
                frames,
                elements: Elements::Made(Box::new(remake)),
                width,
                solves,
            });
        }
        let shape = |f: &FitFrame| (f.rows, f.cols.len());
        let mut elements = match tier {
            Tier::Disk => {
                let cols: Vec<&[usize]> = frames.iter().map(|f| f.cols.as_slice()).collect();
                let heights = frames.iter().map(|f| f.rows).collect();
                Elements::File(ColumnFile::new(heights, &cols, FITS).map_err(of_the_disk)?)
            }
            _ => Elements::Stored(RaggedStore::new(&lens, 1, FITS, tier)?),
        };
        let what = "local MP2 local fits solved at once";
        let _charge = width.charge_soft(what, frames.len());
        let mut written = Ok(());
        Exec::kernel().try_tiles(
            what,
            frames.len(),
            width,
            || (),
            |_, k| {
                let mut out = vec![0.0; lens[k]];
                solves.fetch_add(usize::from(!out.is_empty()), Ordering::Relaxed);
                frames[k].fit(&inputs, &mut out)?;
                Ok::<_, FerricError>(out)
            },
            |k, fit| {
                if written.is_ok() {
                    written = match &mut elements {
                        Elements::File(file) => ArrayView2::from_shape(shape(&frames[k]), &fit)
                            .map_err(|e| FerricError::General(format!("{FITS}: {e}")))
                            .and_then(|x| file.write(k, &[x]).map_err(of_the_disk)),
                        Elements::Stored(store) => store.write_row(k, &fit),
                        _ => Ok(()),
                    };
                }
            },
        )?;
        written?;
        if let Elements::File(file) = &mut elements {
            file.finish().map_err(of_the_disk)?;
        }
        Ok(Self {
            frames,
            elements,
            width,
            solves,
        })
    }

    /// The fits of the occupieds `of` on those of the `virtuals` they have, in that
    /// order and in memory, with what the pairs of them read of the residuals; the
    /// other occupieds have none. All of `copies` are for one tile, whose fits are read
    /// or made side by side; those of a pair, one of many at once, one after another.
    pub fn picked(
        &self,
        dims: &[usize],
        (of, virtuals): (&[usize], &[usize]),
        copies: Copies,
    ) -> Result<FitStore<'static>, FerricError> {
        let mut frames: Vec<FitFrame> = (0..self.occupieds()).map(FitFrame::absent).collect();
        let mut of = of.to_vec();
        for (k, part) in self.parts(dims, &of, virtuals) {
            frames[k] = part;
        }
        of.retain(|&k| frames[k].elements() > 0);
        let mut rows: Vec<Vec<f64>> = frames.iter().map(|_| Vec::new()).collect();
        match &self.elements {
            Elements::File(file) => {
                self.read_parts(file, dims, (&of, &frames), pass_of(copies), &mut rows)?
            }
            _ => Exec::kernel().try_tiles(
                "local MP2 local fits read at once",
                of.len(),
                self.at_once(copies),
                || (),
                |_, r| self.part(dims, of[r], &frames[of[r]]),
                |r, x| rows[of[r]] = x,
            )?,
        }
        Ok(FitStore {
            frames: Arc::new(frames),
            elements: Elements::Picked(rows),
            width: self.width,
            solves: Arc::clone(&self.solves),
        })
    }

    /// A store of the same fits in memory that has none yet: [`FitStore::hold`].
    pub(crate) fn none(&self) -> FitStore<'static> {
        FitStore {
            frames: Arc::clone(&self.frames),
            elements: Elements::Picked(vec![Vec::new(); self.occupieds()]),
            width: self.width,
            solves: Arc::clone(&self.solves),
        }
    }

    /// Put the whole fits of the occupieds `of` into `held`, `width` at once.
    pub(crate) fn hold(
        &self,
        held: &mut FitStore<'static>,
        of: &[usize],
        width: WorkerWidth,
    ) -> Result<(), FerricError> {
        let Elements::Picked(rows) = &mut held.elements else {
            return Err(FerricError::General(format!(
                "{FITS}: not a store of picked fits"
            )));
        };
        Exec::kernel().try_tiles(
            "local MP2 local fits made at once",
            of.len(),
            width,
            || (),
            |_, r| Ok(self.get(of[r])?.x.into_owned().into_raw_vec_and_offset().0),
            |r, x| rows[of[r]] = x,
        )
    }

    /// Drop the fit of `k` that [`FitStore::hold`] put here.
    pub(crate) fn forget(&mut self, k: usize) {
        if let Elements::Picked(rows) = &mut self.elements {
            rows[k] = Vec::new();
        }
    }

    /// Bytes of the whole fit of occupied `k`.
    pub(crate) fn fit_bytes(&self, k: usize) -> usize {
        8 * self.frames[k].elements()
    }

    /// The virtuals of the fit of occupied `k`, their number.
    pub(crate) fn columns(&self, k: usize) -> usize {
        self.frames[k].cols.len()
    }

    /// Bytes that making the fit of occupied `k` takes beside it.
    pub(crate) fn solve_bytes(&self, inputs: &dyn FitInputs, k: usize) -> usize {
        let frame = &self.frames[k];
        let scratch = frame.scratch_bytes(inputs.shell_dims());
        made_bytes(inputs, (k, frame.cols.len()), scratch)
    }

    /// What [`FitStore::picked`] holds of the fit of each of the occupieds `of`.
    fn parts(&self, dims: &[usize], of: &[usize], virtuals: &[usize]) -> Vec<(usize, FitFrame)> {
        let mut of = of.to_vec();
        of.sort_unstable();
        // the shells of the later occupieds
        let mut covered = vec![false; dims.len()];
        let part = |&k: &usize| {
            let part = self.frames[k].part(dims, virtuals, &covered);
            let shells = &self.frames[k].domain.shells;
            shells.iter().for_each(|&p| covered[p] = true);
            (k, part)
        };
        of.iter().rev().map(part).collect()
    }

    /// How many fits [`FitStore::picked`] reads or makes at once.
    fn at_once(&self, copies: Copies) -> WorkerWidth {
        match copies {
            Copies::All => self.width,
            Copies::OffMemory => self.width.within(0),
        }
    }

    /// The elements of the `parts` of the fits of the occupieds `of` into `out`, in one
    /// pass over the file.
    fn read_parts(
        &self,
        file: &ColumnFile,
        dims: &[usize],
        (of, parts): (&[usize], &[FitFrame]),
        pass: Pass,
        out: &mut [Vec<f64>],
    ) -> Result<(), FerricError> {
        let runs = |&k: &usize| column_runs(&positions(&self.frames[k].cols, &parts[k].cols));
        let rows = |&k: &usize| self.rows_of(dims, k, &parts[k]).collect();
        let runs: Vec<_> = of.iter().map(runs).collect();
        let rows: Vec<Vec<Range<usize>>> = of.iter().map(rows).collect();
        for &k in of {
            out[k] = vec![0.0; parts[k].elements()];
        }
        let mut wanted = Vec::with_capacity(of.len());
        for (k, out) in out.iter_mut().enumerate() {
            let Some(r) = of.iter().position(|&m| m == k) else {
                continue;
            };
            let to = ArrayViewMut2::from_shape((parts[k].rows, parts[k].cols.len()), out)
                .map_err(|e| FerricError::General(format!("{FITS}: {e}")))?;
            wanted.push(Wanted {
                k,
                rows: &rows[r],
                runs: &runs[r],
                out: to,
            });
        }
        file.read(wanted, pass)
    }

    /// The rows of the fit of occupied `k` that `part` has.
    fn rows_of<'b>(
        &'b self,
        dims: &'b [usize],
        k: usize,
        part: &'b FitFrame,
    ) -> impl Iterator<Item = Range<usize>> + 'b {
        let first = &self.frames[k].first;
        let shells = part.domain.shells.iter().chain(&part.rest);
        shells.map(move |&p| first[p]..first[p] + dims[p])
    }

    /// The elements of `part` of the fit of occupied `k`, copied or made.
    fn part(&self, dims: &[usize], k: usize, part: &FitFrame) -> Result<Vec<f64>, FerricError> {
        let mut out = vec![0.0; part.elements()];
        let frame = &self.frames[k];
        let runs = column_runs(&positions(&frame.cols, &part.cols));
        let rows = self.rows_of(dims, k, part);
        match &self.elements {
            Elements::Made(remake) => remake(k, part, &mut out)?,
            _ => {
                let whole = self.get(k)?;
                for (out, row) in out.chunks_mut(part.cols.len()).zip(rows.flatten()) {
                    copy_runs(&runs, whole.x.row(row), ArrayViewMut1::from(out));
                }
            }
        }
        Ok(out)
    }

    /// How many fits were made so far, whole or a part: one per occupied that has any,
    /// unless they are made again for each reader.
    pub fn solves(&self) -> usize {
        self.solves.load(Ordering::Relaxed)
    }

    /// The domain of occupied `k`.
    pub fn domain(&self, k: usize) -> &FitDomain {
        &self.frames[k].domain
    }

    /// The number of occupieds.
    pub fn occupieds(&self) -> usize {
        self.frames.len()
    }

    /// Bytes of all fits, wherever they are.
    pub fn bytes(&self) -> usize {
        8 * self.frames.iter().map(FitFrame::elements).sum::<usize>()
    }

    pub fn tier(&self) -> Tier {
        match &self.elements {
            Elements::Stored(_) | Elements::Picked(_) => Tier::Memory,
            Elements::File(_) => Tier::Disk,
            Elements::Made(_) => Tier::Recompute,
        }
    }

    /// The largest number of functions in a domain.
    pub(crate) fn most_fitted(&self) -> usize {
        self.frames.iter().map(|f| f.fitted).max().unwrap_or(0)
    }

    /// The fit of occupied `k`: borrowed in memory, else read or made.
    pub fn get(&self, k: usize) -> Result<OrbitalFit<'_>, FerricError> {
        let frame = &self.frames[k];
        let shape = (frame.rows, frame.cols.len());
        let row: Cow<'_, [f64]> = match &self.elements {
            Elements::Picked(rows) => rows[k].as_slice().into(),
            Elements::Stored(store) => match store.memory_row(k) {
                Some(row) => row.into(),
                None => store.row_vec(k)?.into(),
            },
            Elements::File(file) => {
                let x = file.whole(k)?.into();
                return Ok(OrbitalFit { frame, x });
            }
            Elements::Made(remake) => {
                let mut x = vec![0.0; frame.elements()];
                remake(k, frame, &mut x)?;
                x.into()
            }
        };
        let x = match row {
            Cow::Borrowed(row) => ArrayView2::from_shape(shape, row).map(CowArray::from),
            Cow::Owned(row) => Array2::from_shape_vec(shape, row).map(CowArray::from),
        };
        let x = x.map_err(|e| FerricError::General(format!("local fit of occupied {k}: {e}")))?;
        Ok(OrbitalFit { frame, x })
    }
}

/// How the file is gone over for `copies`.
pub(crate) fn pass_of(copies: Copies) -> Pass {
    match copies {
        Copies::All => Pass::Tile,
        Copies::OffMemory => Pass::Pair,
    }
}

/// The positions of the virtuals `want` in `cols`, `usize::MAX` for those that are
/// not there.
pub(crate) fn positions(cols: &[usize], want: &[usize]) -> Vec<usize> {
    let mut at = vec![usize::MAX; cols.iter().max().map_or(0, |&a| a + 1)];
    cols.iter().enumerate().for_each(|(r, &a)| at[a] = r);
    let of = |a: &usize| at.get(*a).copied().unwrap_or(usize::MAX);
    want.iter().map(of).collect()
}

/// `g (g V g + u V_0)⁻¹ g b`. The diagonal shell blocks of the matrix are those of
/// `V`, because `g² + u = 1`.
struct Solver {
    /// `g` of every function.
    g: Vec<f64>,
    factor: CholeskyFactor,
}

impl Solver {
    fn new(
        mut v: Array2<f64>,
        dims: &[usize],
        domain: &FitDomain,
        k: usize,
    ) -> Result<Self, FerricError> {
        // the shell and g of every function
        let of: Vec<(usize, f64)> = domain
            .shells
            .iter()
            .zip(&domain.u)
            .flat_map(|(&p, &u)| std::iter::repeat_n((p, (1.0 - u).sqrt()), dims[p]))
            .collect();
        for ((p, q), v) in v.indexed_iter_mut() {
            if of[p].0 != of[q].0 {
                *v *= of[p].1 * of[q].1;
            }
        }
        let factor = CholeskyFactor::of(v)
            .map_err(|e| FerricError::General(format!("local fit of occupied {k}: {e}")))?;
        Ok(Self {
            g: of.into_iter().map(|(_, g)| g).collect(),
            factor,
        })
    }

    /// In place in the columns `b`.
    fn solve(&self, b: &mut Array2<f64>) -> Result<(), FerricError> {
        let scale = |b: &mut Array2<f64>| {
            for (mut row, &g) in b.rows_mut().into_iter().zip(&self.g) {
                row.mapv_inplace(|x| g * x);
            }
        };
        scale(b);
        self.factor.solve_in_place(b.view_mut())?;
        scale(b);
        Ok(())
    }
}

/// The partners made at once with the columns gathered for one occupied.
pub(crate) const PARTNERS: usize = 8;

/// The columns of the second factor gathered at once, and the shells of a residual.
const PRODUCT_COLUMNS: usize = 64;
const PRODUCT_SHELLS: usize = 128;

/// `J_ij[a, b]` from the fits of `i` and of its `partners` j, side by side. The
/// residual of `i` must cover the shells of the partners outside the domain of `i`.
pub fn partner_integrals(
    inputs: &dyn FitInputs,
    (i, partners): (&OrbitalFit<'_>, &[&OrbitalFit<'_>]),
    (a, b): (&[usize], &[usize]),
) -> Result<Array2<f64>, FerricError> {
    let (dims, nb) = (inputs.shell_dims(), b.len());
    let shells = &i.frame.domain.shells;
    let at_a = positions(&i.frame.cols, a);
    let mut out = Array2::<f64>::zeros((a.len(), partners.len() * nb));
    let left = i.fitted(dims, &at_a);
    for (j, mut g) in partners
        .iter()
        .zip(out.axis_chunks_iter_mut(Axis(1), nb.max(1)))
    {
        let of_j = j.frame.domain.shells.iter().copied();
        let outside: Vec<usize> = of_j.filter(|&p| !i.frame.fits(p)).collect();
        let columns = b.chunks(PRODUCT_COLUMNS);
        for (b, mut g) in columns.zip(g.axis_chunks_iter_mut(Axis(1), PRODUCT_COLUMNS)) {
            let at_b = positions(&j.frame.cols, b);
            let mut right = Array2::<f64>::zeros((left.nrows(), b.len()));
            inputs.integrals(j.frame.k, (shells, b), right.view_mut())?;
            add_penalty(&mut right, dims, (i, j), &at_b);
            general_mat_mul(1.0, &left.t(), &right, 0.0, &mut g);
            drop(right);
            for shells in outside.chunks(PRODUCT_SHELLS) {
                let left = i.gather(dims, shells, &at_a);
                let right = j.gather(dims, shells, &at_b);
                general_mat_mul(1.0, &left.t(), &right, 1.0, &mut g);
            }
        }
    }
    Ok(out)
}

/// Add `Φ_i c_j` to `x`, whose rows are the domain of `i`.
fn add_penalty(
    x: &mut Array2<f64>,
    dims: &[usize],
    (i, j): (&OrbitalFit<'_>, &OrbitalFit<'_>),
    at_b: &[usize],
) {
    let mut row = 0;
    for (&p, phi) in i.frame.domain.shells.iter().zip(&i.frame.phi) {
        let rows = row..row + dims[p];
        row = rows.end;
        if let Some(phi) = phi.as_ref().filter(|_| j.frame.fits(p)) {
            let c = j.gather(dims, &[p], at_b);
            general_mat_mul(1.0, phi, &c, 1.0, &mut x.slice_mut(s![rows, ..]));
        }
    }
}

/// The integrals of the pairs from the fits of all occupieds. The residual of an
/// occupied has to cover the shells of the later ones only.
pub struct FitTiles<'a> {
    pub inputs: &'a dyn FitInputs,
    pub fits: &'a FitStore<'a>,
    pub scale: f64,
}

/// [`TileSource::row_bytes`] of [`FitTiles`] whose domains have up to `rows` functions.
/// `copied`: whether the coefficients of a block wider than those of the tiles are.
pub(crate) fn product_bytes(
    dims: &[usize],
    rows: usize,
    (partners, block): (usize, usize),
    copied: bool,
) -> usize {
    let in_place = block > LARGEST_BLOCK && !copied;
    let left = if in_place { 0 } else { rows * block };
    let shells = PRODUCT_SHELLS * dims.iter().max().unwrap_or(&0);
    let outside = shells.min(rows) * (block + block.min(PRODUCT_COLUMNS));
    let columns = outside.max(rows * block.min(PRODUCT_COLUMNS));
    // one product is the result, several are copied to it
    let squares = match partners > PARTNERS {
        true => PARTNERS + partners,
        false => partners,
    };
    8 * (left + columns + squares * block * block)
}

/// What one product of a pair takes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PairBytes {
    /// The bytes it holds.
    pub held: usize,
    /// Those that may refuse a run, up to `held`. Not among them: the columns that are
    /// solved only to keep whole blocks, and the copy of coefficients that are not side
    /// by side. A run goes on over its budget for these, and records it.
    pub refused_for: usize,
}

impl PairBytes {
    /// The larger of each.
    pub fn max(self, x: Self) -> Self {
        Self {
            held: self.held.max(x.held),
            refused_for: self.refused_for.max(x.refused_for),
        }
    }

    /// `f` of each.
    pub fn map(self, f: impl Fn(usize) -> usize) -> Self {
        Self {
            held: f(self.held),
            refused_for: f(self.refused_for),
        }
    }
}

impl From<usize> for PairBytes {
    fn from(bytes: usize) -> Self {
        Self {
            held: bytes,
            refused_for: bytes,
        }
    }
}

impl FitTiles<'_> {
    /// Bytes the integrals of occupied `k` with `partners` take on whole blocks of the
    /// `virtuals`, each of up to `block`: what [`Copies::OffMemory`] copies, then what
    /// makes these or one [`TileSource::row`].
    pub fn pair_bytes(
        &self,
        (k, partners): (usize, Range<usize>),
        virtuals: &[usize],
        block: usize,
    ) -> PairBytes {
        let dims = self.inputs.shell_dims();
        let later: Vec<usize> = partners.collect();
        let mut both = [&[k], later.as_slice()].concat();
        both.sort_unstable();
        both.dedup();
        let frames = &self.fits.frames;
        let (mut fits, mut made) = (0, PairBytes::default());
        // whether the coefficients of k are read in place, as [`OrbitalFit::fitted`] does
        let side_by_side = |cols: &[usize]| {
            let runs = column_runs(&positions(cols, virtuals));
            block >= virtuals.len() && matches!(runs[..], [(0, _, n)] if n == virtuals.len())
        };
        let mut in_place = side_by_side(&frames[k].cols);
        if self.fits.tier() != Tier::Memory {
            let parts = self.fits.parts(dims, &both, virtuals);
            in_place = parts
                .iter()
                .any(|(m, part)| *m == k && side_by_side(&part.cols));
            fits = parts.iter().map(|(_, part)| 8 * part.elements()).sum();
            let one = |(m, part): &(usize, FitFrame)| {
                let columns = frames[*m].cols.len();
                PairBytes {
                    held: part.solve_scratch_bytes(dims, columns),
                    refused_for: part.scratch_bytes(dims),
                }
                .map(|scratch| made_bytes(self.inputs, (*m, columns), scratch))
            };
            made = match self.fits.tier() {
                Tier::Recompute => parts.iter().map(one).fold(made, PairBytes::max),
                _ => {
                    let asked = |(m, part): &(usize, FitFrame)| (frames[*m].rows, part.cols.len());
                    ColumnFile::buffer_bytes(parts.iter().map(asked), Pass::Pair).into()
                }
            };
        }
        let (held, read) = self.inputs.off_memory_bytes(&later, virtuals.len());
        let rows = both.iter().map(|&m| frames[m].fitted).max().unwrap_or(0);
        let product = |copied| product_bytes(dims, rows, (later.len(), block), copied);
        let product = PairBytes {
            held: product(!in_place),
            refused_for: product(false),
        };
        made.max(read.into())
            .max(product.map(|x| held + x))
            .map(|x| fits + x)
    }
}

impl TileSource for FitTiles<'_> {
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        (a, b): (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        let own = self.fits.get(k)?;
        let later: Vec<usize> = partners.collect();
        let product = |js: &[usize]| {
            let others = js
                .iter()
                .map(|&j| (j != k).then(|| self.fits.get(j)).transpose())
                .collect::<Result<Vec<_>, _>>()?;
            let others: Vec<_> = others.iter().map(|o| o.as_ref().unwrap_or(&own)).collect();
            let mut g = partner_integrals(self.inputs, (&own, &others), (a, b))?;
            g.mapv_inplace(|x| self.scale * x);
            Ok::<_, FerricError>(g)
        };
        if later.len() <= PARTNERS {
            return product(&later);
        }
        let mut out = Array2::<f64>::zeros((a.len(), later.len() * b.len()));
        for (w, js) in later.chunks(PARTNERS).enumerate() {
            let g = product(js)?;
            let first = w * PARTNERS * b.len();
            out.slice_mut(s![.., first..first + g.ncols()]).assign(&g);
        }
        Ok(out)
    }

    /// The columns gathered for one occupied and for one partner, the integrals of one
    /// product and the result.
    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        let dims = self.inputs.shell_dims();
        product_bytes(dims, self.fits.most_fitted(), (partners, block), true)
    }

    /// Of the three-index integrals only those of the partners, and after the fits,
    /// which are made from others.
    fn gathered(
        &self,
        (k, partners): (&[usize], &[usize]),
        virtuals: &[usize],
        copies: Copies,
    ) -> Result<Option<Box<dyn TileSource + '_>>, FerricError> {
        let fits = match (copies, self.fits.tier()) {
            (Copies::OffMemory, Tier::Memory) => None,
            _ => {
                let mut both = [k, partners].concat();
                both.sort_unstable();
                both.dedup();
                let dims = self.inputs.shell_dims();
                Some(self.fits.picked(dims, (&both, virtuals), copies)?)
            }
        };
        let inputs = self.inputs.gathered(partners, virtuals, copies)?;
        if inputs.is_none() && fits.is_none() {
            return Ok(None);
        }
        Ok(Some(Box::new(GatheredTiles {
            of: self,
            inputs,
            fits,
        })))
    }

    /// The copies, and what the fits read or made at once take.
    fn gathered_bytes(&self, occupieds: usize, n: usize, copies: Copies) -> usize {
        let dims = self.inputs.shell_dims();
        let most =
            |of: &dyn Fn(&FitFrame) -> usize| self.fits.frames.iter().map(of).max().unwrap_or(0);
        let copy = most(&|f| 8 * f.rows * f.cols.len().min(n));
        let at_once = self.fits.at_once(copies).width.min(occupieds);
        let fits = match (copies, self.fits.tier()) {
            (Copies::OffMemory, Tier::Memory) => 0,
            (_, Tier::Memory) => occupieds * copy,
            (_, Tier::Disk) => {
                let asked = |f: &FitFrame| (f.rows, f.cols.len().min(n));
                let asked = self.fits.frames.iter().map(asked);
                occupieds * copy + ColumnFile::buffer_bytes(asked, pass_of(copies))
            }
            (_, Tier::Recompute) => {
                let made = |f: &FitFrame| {
                    let asked = (f.k, f.cols.len());
                    made_bytes(self.inputs, asked, f.scratch_bytes(dims))
                };
                occupieds * copy + at_once * most(&made)
            }
        };
        fits + self.inputs.gathered_bytes(occupieds, n, copies)
    }
}

/// [`FitTiles`] on the columns of one tile: the products then read whole rows.
struct GatheredTiles<'a> {
    of: &'a FitTiles<'a>,
    inputs: Option<Box<dyn FitInputs + 'a>>,
    fits: Option<FitStore<'static>>,
}

impl GatheredTiles<'_> {
    fn tiles(&self) -> FitTiles<'_> {
        FitTiles {
            inputs: self.inputs.as_deref().unwrap_or(self.of.inputs),
            fits: self.fits.as_ref().unwrap_or(self.of.fits),
            scale: self.of.scale,
        }
    }
}

impl TileSource for GatheredTiles<'_> {
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        on: (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        self.tiles().row(k, partners, on)
    }

    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        self.tiles().row_bytes(partners, block)
    }
}

/// [`FitInputs`] of a metric and a three-index tensor `(naux, no·nv)` in memory.
#[derive(Clone, Copy)]
pub struct DenseInputs<'a> {
    pub dims: &'a [usize],
    pub offsets: &'a [usize],
    pub v: ArrayView2<'a, f64>,
    pub b: ArrayView2<'a, f64>,
    pub nv: usize,
}

impl DenseInputs<'_> {
    fn rows(&self, p: &[usize]) -> Vec<usize> {
        p.iter()
            .flat_map(|&p| self.offsets[p]..self.offsets[p] + self.dims[p])
            .collect()
    }
}

impl FitInputs for DenseInputs<'_> {
    fn shell_dims(&self) -> &[usize] {
        self.dims
    }

    fn metric(&self, p: &[usize], q: &[usize]) -> Result<Array2<f64>, FerricError> {
        let (rows, cols) = (self.rows(p), self.rows(q));
        Ok(Array2::from_shape_fn((rows.len(), cols.len()), |(r, c)| {
            self.v[(rows[r], cols[c])]
        }))
    }

    fn integrals(
        &self,
        k: usize,
        (p, cols): (&[usize], &[usize]),
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError> {
        let at: Vec<usize> = cols.iter().map(|&a| k * self.nv + a).collect();
        let runs = column_runs(&at);
        for (row, out) in self.rows(p).into_iter().zip(out.rows_mut()) {
            copy_runs(&runs, self.b.row(row), out);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO: usize = 3;
    const NV: usize = 4;
    /// Shells of 1, 3 and 5 functions along a line, two at each point.
    const DIMS: [usize; 8] = [1, 3, 5, 1, 3, 3, 1, 5];

    struct Case {
        offsets: Vec<usize>,
        points: Vec<[f64; 3]>,
        centres: Vec<[f64; 3]>,
        v: Array2<f64>,
        b: Array2<f64>,
    }

    fn case() -> Case {
        let offsets: Vec<usize> = DIMS
            .iter()
            .scan(0, |at, d| Some(std::mem::replace(at, *at + d)))
            .collect();
        let n: usize = DIMS.iter().sum();
        let points: Vec<[f64; 3]> = (0..8).map(|p| [3.0 * (p / 2) as f64, 0.0, 0.0]).collect();
        let m = Array2::from_shape_fn((n, n), |(p, q)| ((3 * p + 5 * q + p * q) as f64).sin());
        let mut v = m.dot(&m.t()) * 0.05;
        v.diag_mut().iter_mut().for_each(|x| *x += 1.0);
        let b = Array2::from_shape_fn((n, NO * NV), |(p, x)| {
            ((2 * p + 7 * x + p * x) as f64).cos()
        });
        Case {
            offsets,
            points,
            centres: (0..NO).map(|i| [0.5 + 4.0 * i as f64, 0.2, 0.0]).collect(),
            v,
            b,
        }
    }

    impl Case {
        fn inputs(&self) -> DenseInputs<'_> {
            DenseInputs {
                dims: &DIMS,
                offsets: &self.offsets,
                v: self.v.view(),
                b: self.b.view(),
                nv: NV,
            }
        }

        fn fits(&self, window: FitWindow) -> FitStore<'_> {
            self.fits_at(window, Tier::Memory)
        }

        fn fits_at(&self, window: FitWindow, tier: Tier) -> FitStore<'_> {
            let of = |(k, &centre): (usize, &[f64; 3])| {
                let domain = FitDomain::new(centre, &self.points, window);
                let rest: Vec<usize> = (0..DIMS.len())
                    .filter(|p| !domain.shells.contains(p))
                    .collect();
                FitFrame::new(&self.inputs(), k, domain, (0..NV).collect(), rest).unwrap()
            };
            let frames = self.centres.iter().enumerate().map(of).collect();
            FitStore::new(self.inputs(), frames, tier, 1 << 30).unwrap()
        }

        fn pair(&self, fits: &FitStore<'_>, i: usize, j: usize) -> Array2<f64> {
            let all: Vec<usize> = (0..NV).collect();
            partner_integrals(
                &self.inputs(),
                (&fits.get(i).unwrap(), &[&fits.get(j).unwrap()]),
                (&all, &all),
            )
            .unwrap()
        }

        fn b_of(&self, i: usize) -> ArrayView2<'_, f64> {
            self.b.slice(s![.., i * NV..(i + 1) * NV])
        }

        fn global(&self, i: usize, j: usize) -> Array2<f64> {
            use ndarray_linalg::InverseC;
            self.b_of(i)
                .t()
                .dot(&self.v.invc().unwrap())
                .dot(&self.b_of(j))
        }

        /// The coefficients of a fit over every aux function, zero outside its domain.
        fn dense_c(&self, fit: &OrbitalFit<'_>) -> Array2<f64> {
            let mut c = Array2::zeros((self.v.nrows(), NV));
            for &p in &fit.frame.domain.shells {
                let to = self.offsets[p]..self.offsets[p] + DIMS[p];
                let at = fit.frame.first[p]..fit.frame.first[p] + DIMS[p];
                c.slice_mut(s![to, ..]).assign(&fit.x.slice(s![at, ..]));
            }
            c
        }
    }

    fn off(x: &Array2<f64>, y: &Array2<f64>) -> f64 {
        (x - y).iter().fold(0.0, |m, d| m.max(d.abs()))
    }

    /// The radii at which every fit is partial.
    const LOCAL: FitWindow = FitWindow {
        inner: 2.0,
        outer: 7.0,
    };

    #[test]
    fn a_wide_window_is_the_global_fit() {
        let c = case();
        let fits = c.fits(FitWindow::around(1e5));
        let local = c.fits(LOCAL);
        for i in 0..NO {
            for j in 0..NO {
                assert!(off(&c.pair(&fits, i, j), &c.global(i, j)) < 1e-11);
                assert!(off(&c.pair(&local, i, j), &c.global(i, j)) > 1e-6);
            }
        }
    }

    /// The short form of the integrals is the robust one,
    /// `c_iᵀ B_j + B_iᵀ c_j − c_iᵀ V c_j`, and the coefficients solve the equations
    /// with the penalty.
    #[test]
    fn the_integrals_are_the_robust_ones() {
        let c = case();
        let fits = c.fits(LOCAL);
        let in_window = |f: &FitFrame| f.phi.iter().flatten().count();
        assert!(fits.frames.iter().all(|f| in_window(f) > 0));
        assert!(fits
            .frames
            .iter()
            .any(|f| f.domain.shells.len() < DIMS.len()));
        for i in 0..NO {
            for j in 0..NO {
                let (ci, cj) = (
                    c.dense_c(&fits.get(i).unwrap()),
                    c.dense_c(&fits.get(j).unwrap()),
                );
                let want =
                    ci.t().dot(&c.b_of(j)) + c.b_of(i).t().dot(&cj) - ci.t().dot(&c.v).dot(&cj);
                assert!(off(&c.pair(&fits, i, j), &want) < 1e-11, "({i}, {j})");
            }
            let residual = &c.b_of(i) - &c.v.dot(&c.dense_c(&fits.get(i).unwrap()));
            for (x, (&p, &u)) in fits.frames[i]
                .domain
                .shells
                .iter()
                .zip(&fits.frames[i].domain.u)
                .enumerate()
            {
                let rows = c.offsets[p]..c.offsets[p] + DIMS[p];
                let at = residual.slice(s![rows, ..]).to_owned();
                let want = match &fits.frames[i].phi[x] {
                    None => Array2::zeros(at.dim()),
                    Some(phi) => phi.dot(&fits.get(i).unwrap().gather(&DIMS, &[p], &[0, 1, 2, 3])),
                };
                assert!(off(&at, &want) < 1e-11, "shell {p}, u = {u}");
            }
        }
    }

    /// [`FitNorms::bound`] is over every integral, and none of its three terms can be
    /// left out: where one makes the integrals, the bound without it is below them.
    #[test]
    fn every_term_of_the_bound_is_needed() {
        let c = case();
        let norms = |fits: &FitStore<'_>, k: usize| {
            let fit = fits.get(k).unwrap();
            let b: Vec<f64> = (0..DIMS.len())
                .map(|p| {
                    let rows = c.offsets[p]..c.offsets[p] + DIMS[p];
                    largest_column(c.b_of(k).slice(s![rows, ..]))
                })
                .collect();
            (FitNorms::new(&DIMS, &fit), b)
        };
        let largest = |g: &Array2<f64>| g.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let fits = c.fits(LOCAL);
        for i in 0..NO {
            for j in 0..NO {
                let ((x, _), (y, b)) = (norms(&fits, i), norms(&fits, j));
                assert!(
                    largest(&c.pair(&fits, i, j)) <= x.bound(&y, &b),
                    "({i}, {j})"
                );
            }
        }
        // one aux function: J = c_i (B_j + phi_i c_j) + R_i c_j, a product of numbers
        let one = |c: f64, r: f64, phi: f64| FitNorms {
            c: vec![c],
            r: vec![r],
            phi: vec![phi],
        };
        let of = |i: &FitNorms, b: f64| i.bound(&one(1.0, 0.0, 0.0), &[b]);
        for (i, b, whole) in [
            (one(2.0, 0.0, 0.0), 3.0, 6.0),
            (one(2.0, 0.0, 5.0), 0.0, 10.0),
            (one(0.0, 7.0, 0.0), 3.0, 7.0),
        ] {
            assert!((whole..whole * (1.0 + 1e-8)).contains(&of(&i, b)));
        }
    }

    /// The integrals of (i, j) and (j, i) are transposes.
    #[test]
    fn both_orders_of_a_pair_agree() {
        let c = case();
        let fits = c.fits(LOCAL);
        for (i, j) in [(0, 0), (0, 1), (0, 2), (1, 2)] {
            let mirror = c.pair(&fits, j, i).reversed_axes();
            assert!(off(&c.pair(&fits, i, j), &mirror) < 1e-11);
        }
    }

    /// Nothing steps where shells enter the window or leave it: the second difference
    /// over 1e-5 Bohr around either radius is of the order of the step squared. In a
    /// closed window the shells come in with a step.
    #[test]
    fn shells_come_and_go_without_a_step() {
        let mut c = case();
        let h = 1e-5;
        let mut second = |r: f64, window: FitWindow| {
            // the point at 6 Bohr from the origin is at distance r of occupied 0
            let mut at = |r: f64| {
                c.centres[0] = [6.0 - r, 0.0, 0.0];
                let fits = c.fits(window);
                c.pair(&fits, 0, 2)
            };
            off(&(at(r - h) + at(r + h)), &(at(r) * 2.0))
        };
        for r in [LOCAL.inner, LOCAL.outer] {
            assert!(second(r, LOCAL) < 1e-7, "radius {r}");
        }
        let closed = FitWindow {
            inner: 3.5,
            outer: 3.5,
        };
        assert!(second(3.5, closed) > 1e-5);
    }

    /// Columns can be picked in any subset; a virtual without integrals is zero.
    /// Integrals that are not in memory: a copy of 1000 bytes read through 5000.
    #[derive(Clone)]
    struct Far<'a>(DenseInputs<'a>);

    impl FitInputs for Far<'_> {
        fn shell_dims(&self) -> &[usize] {
            self.0.shell_dims()
        }

        fn metric(&self, p: &[usize], q: &[usize]) -> Result<Array2<f64>, FerricError> {
            self.0.metric(p, q)
        }

        fn integrals(
            &self,
            k: usize,
            on: (&[usize], &[usize]),
            out: ArrayViewMut2<'_, f64>,
        ) -> Result<(), FerricError> {
            self.0.integrals(k, on, out)
        }

        fn off_memory_bytes(&self, of: &[usize], _: usize) -> (usize, usize) {
            (1000 * of.len(), 5000 * of.len())
        }
    }

    /// What the integrals of a fit are read through is part of what making it takes.
    #[test]
    fn a_fit_is_charged_with_the_integrals_it_reads() {
        let c = case();
        let window = FitWindow {
            inner: 3.0,
            outer: 6.0,
        };
        let near = c.fits_at(window, Tier::Recompute);
        let frames = near.frames.as_ref().clone();
        let budget = 1 << 14;
        let far = FitStore::new(Far(c.inputs()), frames.clone(), Tier::Recompute, budget).unwrap();
        for f in &frames {
            let solve = f.scratch_bytes(&DIMS);
            assert_eq!(near.solve_bytes(&c.inputs(), f.k), solve);
            let want = (1000 + solve).max(5000);
            assert_eq!(far.solve_bytes(&Far(c.inputs()), f.k), want);
        }
        let near = FitStore::new(c.inputs(), frames, Tier::Recompute, budget).unwrap();
        assert!(far.width.width < near.width.width);
    }

    /// Only an error of the scratch disk is one that a run without it can go on from.
    #[test]
    fn a_failed_factorization_is_no_disk_error() {
        use ferric_tensors::store::scratch::with_room_for_writes;
        let mut c = case();
        let window = FitWindow {
            inner: 3.0,
            outer: 6.0,
        };
        let frames = c.fits(window).frames.as_ref().clone();
        let store =
            |c: &Case| FitStore::new(c.inputs(), frames.clone(), Tier::Disk, 1 << 30).map(|_| ());
        store(&c).unwrap();
        let full = with_room_for_writes(0, || store(&c));
        assert!(matches!(full, Err(FerricError::Io(_))), "{full:?}");
        c.v.mapv_inplace(|x| -x);
        let e = store(&c).unwrap_err();
        assert!(!matches!(e, FerricError::Io(_)), "{e}");
    }

    #[test]
    fn picked_columns_are_those_of_the_square() {
        let c = case();
        let fits = c.fits(LOCAL);
        let whole = c.pair(&fits, 0, 1);
        let part = partner_integrals(
            &c.inputs(),
            (&fits.get(0).unwrap(), &[&fits.get(1).unwrap()]),
            (&[1, 3], &[0, 2]),
        )
        .unwrap();
        let want = whole.select(Axis(0), &[1, 3]).select(Axis(1), &[0, 2]);
        assert!(off(&part, &want) < 1e-13);
        assert_eq!(positions(&[1, 4], &[0, 1, 4]), [usize::MAX, 0, 1]);
    }

    /// A row of the tiles holds the integrals of its pairs, with the same bits
    /// wherever the fits are.
    #[test]
    fn rows_are_the_integrals_on_every_tier() {
        let c = case();
        let inputs = c.inputs();
        let (a, b): (&[usize], &[usize]) = (&[0, 2], &[1, 3]);
        let rows = [Tier::Memory, Tier::Disk, Tier::Recompute].map(|tier| {
            let fits = c.fits_at(LOCAL, tier);
            assert_eq!((fits.tier(), fits.occupieds()), (tier, NO));
            let tiles = FitTiles {
                inputs: &inputs,
                fits: &fits,
                scale: 2.0,
            };
            tiles.row(1, 1..NO, (a, b)).unwrap()
        });
        let fits = c.fits(LOCAL);
        for (w, j) in (1..NO).enumerate() {
            let got = rows[0].slice(s![.., w * 2..(w + 1) * 2]).to_owned();
            let want = c.pair(&fits, 1, j).select(Axis(0), a).select(Axis(1), b) * 2.0;
            assert!(off(&got, &want) < 1e-11, "(1, {j})");
        }
        // beyond one product the partners come in several
        let fits_many = c.fits(LOCAL);
        let own = fits_many.get(0).unwrap();
        let next = fits_many.get(2).unwrap();
        let both = partner_integrals(&inputs, (&own, &[&own, &next]), (a, b)).unwrap();
        for (w, j) in [0, 2].into_iter().enumerate() {
            let got = both.slice(s![.., w * 2..(w + 1) * 2]).to_owned();
            let want = c
                .pair(&fits_many, 0, j)
                .select(Axis(0), a)
                .select(Axis(1), b);
            assert!(off(&got, &want) < 1e-11, "(0, {j}) of two partners");
        }
        assert_eq!(rows[0], rows[1]);
        assert_eq!(rows[0], rows[2]);
    }

    /// A part of a fit has the bits of the whole one in every tier, also where the
    /// fit takes several solves and its residual several products; so have the integrals
    /// from copies and from the fits themselves.
    #[test]
    fn a_part_of_a_fit_has_the_bits_of_the_whole() {
        const N: usize = 40;
        const NV: usize = 2 * SOLVE_COLUMNS + 11;
        let dims: Vec<usize> = (0..N).map(|p| [1, 3, 5][p % 3]).collect();
        let offsets: Vec<usize> = (0..N).map(|p| dims[..p].iter().sum()).collect();
        let n: usize = dims.iter().sum();
        let near = |p: usize, q: usize| (-0.3 * p.abs_diff(q) as f64).exp();
        let v = Array2::from_shape_fn((n, n), |(p, q)| match p == q {
            true => 8.0,
            false => near(p, q),
        });
        let b = Array2::from_shape_fn((n, NO * NV), |(p, x)| ((3 * p + 7 * x) as f64).sin());
        let inputs = DenseInputs {
            dims: &dims,
            offsets: &offsets,
            v: v.view(),
            b: b.view(),
            nv: NV,
        };
        let points: Vec<[f64; 3]> = (0..N).map(|p| [p as f64, 0.0, 0.0]).collect();
        let window = FitWindow {
            inner: 6.0,
            outer: 9.0,
        };
        let domains = fit_domains(
            &[[4.0; 3], [20.0; 3], [34.0; 3]].map(|c| [c[0], 0.0, 0.0]),
            &points,
            window,
        );
        let frames = || -> Vec<FitFrame> {
            let of = |(k, d): (usize, &FitDomain)| {
                let later = domains[k..].iter().flat_map(|d| d.shells.iter().copied());
                let mut rest: Vec<usize> = later.filter(|p| !d.shells.contains(p)).collect();
                rest.sort_unstable();
                rest.dedup();
                // occupied 1 has no integrals with every fifth virtual
                let cols = (0..NV).filter(|a| k != 1 || a % 5 != 0).collect();
                FitFrame::new(&inputs, k, d.clone(), cols, rest).unwrap()
            };
            domains.iter().enumerate().map(of).collect()
        };
        assert!(frames()[0].rest.len() > 2 * RESIDUAL_SHELLS / 2);
        let virtuals: Vec<usize> = (0..NV).filter(|a| a % 3 != 1).rev().collect();
        let (a, b_cols) = virtuals.split_at(20);
        let on = [2, 0, 1];
        let whole = FitStore::new(inputs, frames(), Tier::Memory, 1 << 30).unwrap();
        let mut first: Option<Array2<f64>> = None;
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            let fits = FitStore::new(inputs, frames(), tier, 1 << 30).unwrap();
            let part = fits.picked(&dims, (&on, &virtuals), Copies::All).unwrap();
            for k in 0..NO {
                let (x, of) = (part.get(k).unwrap(), whole.get(k).unwrap());
                let at = positions(&of.frame.cols, &x.frame.cols);
                assert!(x.frame.cols.len() > SOLVE_COLUMNS);
                let shells: Vec<usize> = x
                    .frame
                    .domain
                    .shells
                    .iter()
                    .chain(&x.frame.rest)
                    .copied()
                    .collect();
                assert_eq!(
                    x.x,
                    of.gather(&dims, &shells, &at),
                    "{tier:?}, occupied {k}"
                );
            }
            let tiles = FitTiles {
                inputs: &inputs,
                fits: &fits,
                scale: 2.0,
            };
            let wide: Vec<usize> = (0..NV).collect();
            for copies in [Copies::All, Copies::OffMemory] {
                let near = tiles.gathered((&on, &on), &wide, copies).unwrap();
                let source: &dyn TileSource = near.as_deref().unwrap_or(&tiles);
                let row = source.row(0, 0..NO, (a, b_cols)).unwrap();
                let want = first.get_or_insert_with(|| row.clone());
                assert_eq!(&row, want, "{tier:?}, {copies:?}");
            }
        }
    }

    /// Fits, parts and integrals of no virtuals, no partners and no residual.
    #[test]
    fn nothing_to_fit_is_no_error() {
        let c = case();
        let inputs = c.inputs();
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            let domain = |k: usize| FitDomain::new(c.centres[k], &c.points, LOCAL);
            let frames = vec![
                FitFrame::new(&inputs, 0, domain(0), Vec::new(), Vec::new()).unwrap(),
                FitFrame::absent(1),
                FitFrame::new(&inputs, 2, domain(2), vec![1], Vec::new()).unwrap(),
            ];
            let fits = FitStore::new(inputs, frames, tier, 0).unwrap();
            let tiles = FitTiles {
                inputs: &inputs,
                fits: &fits,
                scale: 1.0,
            };
            assert_eq!(tiles.row(2, 2..3, (&[], &[0, 1])).unwrap().dim(), (0, 2));
            assert_eq!(tiles.row(2, 2..3, (&[1], &[])).unwrap().dim(), (1, 0));
            assert_eq!(tiles.row(2, 3..3, (&[1], &[1])).unwrap().dim(), (1, 0));
            // a virtual the fit does not have
            let g = tiles.row(0, 0..1, (&[0], &[3])).unwrap();
            assert_eq!(g, Array2::<f64>::zeros((1, 1)));
            let part = fits.picked(&DIMS, (&[0, 1, 2], &[]), Copies::All).unwrap();
            assert_eq!(part.bytes(), 0);
        }
        let none = FitStore::new(inputs, Vec::new(), Tier::Memory, 0).unwrap();
        assert_eq!((none.occupieds(), none.bytes()), (0, 0));
    }

    #[test]
    fn the_penalty_runs_from_whole_to_absent() {
        let w = FitWindow::around(10.0);
        assert_eq!((w.penalty(10.0), w.penalty(13.0)), (0.0, 1.0));
        assert_eq!(w.penalty(11.5), 0.25);
        assert_eq!(FitWindow::around(f64::INFINITY).penalty(1e9), 0.0);
        let near = FitDomain::new([0.0; 3], &[[0.0; 3], [11.5, 0.0, 0.0], [13.0, 0.0, 0.0]], w);
        assert_eq!((near.shells, near.u), (vec![0, 1], vec![0.0, 0.25]));
    }
}
