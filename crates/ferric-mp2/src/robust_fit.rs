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

use crate::cutoff::smoothstep;
use crate::occupied_weights::TileSource;
use ferric_core::exec::{Exec, WorkerWidth};
use ferric_core::FerricError;
use ferric_tensors::store::{RaggedStore, StoreWant, Tier};
use ndarray::linalg::general_mat_mul;
use ndarray::{
    s, Array2, ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2, Axis, CowArray, Ix2,
};
use std::ops::Range;
use std::sync::Arc;

/// The outer radius of the default window over the inner one.
pub const FIT_WINDOW: f64 = 1.3;

/// Right-hand sides solved at once. A constant, so the bits of the coefficients
/// follow the shape alone.
const SOLVE_COLUMNS: usize = 256;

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

    /// The same integrals of the `occupieds` from a copy in memory with the columns in
    /// the order of `virtuals`; `None` where a copy brings nothing.
    fn gathered(
        &self,
        _occupieds: &[usize],
        _virtuals: &[usize],
    ) -> Result<Option<Box<dyn FitInputs + '_>>, FerricError> {
        Ok(None)
    }

    /// Bytes of [`FitInputs::gathered`] of `occupieds` occupieds on `n` virtuals.
    fn gathered_bytes(&self, _occupieds: usize, _n: usize) -> usize {
        0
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

    /// The coefficients and the residual into `out`, [`FitFrame::elements`] long.
    pub fn fit(&self, inputs: &dyn FitInputs, out: &mut [f64]) -> Result<(), FerricError> {
        if self.elements() == 0 {
            return Ok(());
        }
        let (dims, shells) = (inputs.shell_dims(), &self.domain.shells);
        let v = inputs.metric(shells, shells)?;
        let mut b = Array2::<f64>::zeros((self.fitted, self.cols.len()));
        inputs.integrals(self.k, (shells, &self.cols), b.view_mut())?;
        let c = solve(v, dims, &self.domain, b, self.k)?;
        let shape = (self.rows, self.cols.len());
        let mut out = ArrayViewMut2::from_shape(shape, out)
            .map_err(|e| FerricError::General(format!("local fit of occupied {}: {e}", self.k)))?;
        out.slice_mut(s![..self.fitted, ..]).assign(&c);
        if !self.rest.is_empty() {
            let mut r = out.slice_mut(s![self.fitted.., ..]);
            r.fill(0.0);
            inputs.integrals(self.k, (&self.rest, &self.cols), r.view_mut())?;
            general_mat_mul(-1.0, &inputs.metric(&self.rest, shells)?, &c, 1.0, &mut r);
        }
        Ok(())
    }

    /// Bytes [`FitFrame::fit`] holds at most beside `out`: the metric with its
    /// factor and transpose and the columns of one solve, or the integrals or the
    /// metric rows of the residual; and the coefficients.
    pub fn scratch_bytes(&self) -> usize {
        let (n, rest, cols) = (self.fitted, self.rows - self.fitted, self.cols.len());
        let solve = 2 * n * n + 2 * n * cols.min(SOLVE_COLUMNS);
        8 * (n * cols + solve.max(rest * n.max(cols)))
    }
}

/// The fit of one occupied.
#[derive(Debug, Clone)]
pub struct OrbitalFit<'a> {
    frame: &'a FitFrame,
    x: CowArray<'a, f64, Ix2>,
}

impl OrbitalFit<'_> {
    /// The rows of shell `p`, which is listed.
    fn shell(&self, dims: &[usize], p: usize) -> ArrayView2<'_, f64> {
        let first = self.frame.first[p];
        self.x.slice(s![first..first + dims[p], ..])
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
    for (to, &from) in at.iter().enumerate().filter(|(_, &c)| c != usize::MAX) {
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
    for &(t, f, n) in runs {
        to.slice_mut(s![t..t + n]).assign(&from.slice(s![f..f + n]));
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

/// The fits of all occupieds: in memory, on scratch disk or made again whenever
/// one is read. The same bits each way.
pub struct FitStore<'a> {
    frames: Arc<Vec<FitFrame>>,
    store: RaggedStore<'a>,
    /// How many fits are read or made at once.
    width: WorkerWidth,
}

const FITS: &str = "local MP2 coefficients and residuals of the local fits";

impl<'a> FitStore<'a> {
    /// The plan entry of the fits of `frames`.
    pub fn want(frames: &[FitFrame]) -> StoreWant {
        let lens: Vec<usize> = frames.iter().map(FitFrame::elements).collect();
        RaggedStore::want(FITS, &lens, 1).recomputable()
    }

    /// The fits of `frames` at `tier`; `budget` bytes bound how many are solved at
    /// once.
    pub fn new<I: FitInputs + Send + Clone + 'a>(
        inputs: I,
        frames: Vec<FitFrame>,
        tier: Tier,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let lens: Vec<usize> = frames.iter().map(FitFrame::elements).collect();
        let one = |f: &FitFrame| f.scratch_bytes() + 8 * f.elements();
        let one = frames.iter().map(one).max().unwrap_or(0);
        let width = WorkerWidth::beside(one, 0, budget);
        let frames = Arc::new(frames);
        if tier == Tier::Recompute {
            let of = Arc::clone(&frames);
            let make = move |k: usize, out: &mut [f64]| of[k].fit(&inputs, out);
            let store = RaggedStore::build(&lens, 1, FITS, tier, make)?;
            return Ok(Self {
                frames,
                store,
                width,
            });
        }
        let mut store = RaggedStore::new(&lens, 1, FITS, tier)?;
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
                frames[k].fit(&inputs, &mut out)?;
                Ok::<_, FerricError>(out)
            },
            |k, fit| {
                if written.is_ok() {
                    written = store.write_row(k, &fit);
                }
            },
        )?;
        written?;
        store.finish_writes()?;
        Ok(Self {
            frames,
            store,
            width,
        })
    }

    /// The fits of the occupieds `of` on those of the `virtuals` they have, in that
    /// order and in memory; the other occupieds have none.
    pub fn picked(
        &self,
        of: &[usize],
        virtuals: &[usize],
    ) -> Result<FitStore<'static>, FerricError> {
        let mut frames: Vec<FitFrame> = (0..self.occupieds()).map(FitFrame::absent).collect();
        for &k in of {
            let mut frame = self.frames[k].clone();
            let has = positions(&frame.cols, virtuals);
            let kept = virtuals.iter().zip(has).filter(|&(_, at)| at != usize::MAX);
            frame.cols = kept.map(|(&a, _)| a).collect();
            frames[k] = frame;
        }
        let lens: Vec<usize> = frames.iter().map(FitFrame::elements).collect();
        let mut store = RaggedStore::new(&lens, 1, FITS, Tier::Memory)?;
        let read: Vec<usize> = of.iter().copied().filter(|&k| lens[k] > 0).collect();
        let mut written = Ok(());
        Exec::kernel().try_tiles(
            "local MP2 local fits read at once",
            read.len(),
            self.width,
            || (),
            |_, r| {
                let k = read[r];
                let at = positions(&self.frames[k].cols, &frames[k].cols);
                let x = self.get(k)?.x.select(Axis(1), &at);
                Ok::<_, FerricError>(x.iter().copied().collect::<Vec<f64>>())
            },
            |r, x| {
                if written.is_ok() {
                    written = store.write_row(read[r], &x);
                }
            },
        )?;
        written?;
        store.finish_writes()?;
        Ok(FitStore {
            frames: Arc::new(frames),
            store,
            width: self.width,
        })
    }

    /// The number of occupieds.
    pub fn occupieds(&self) -> usize {
        self.frames.len()
    }

    /// Bytes of all fits, wherever they are.
    pub fn bytes(&self) -> usize {
        8 * self.store.total()
    }

    pub fn tier(&self) -> Tier {
        self.store.tier()
    }

    /// The largest number of functions in a domain or a residual, and of virtuals.
    fn largest(&self) -> (usize, usize) {
        let of = |f: fn(&FitFrame) -> usize| self.frames.iter().map(f).max().unwrap_or(0);
        (of(|f| f.rows), of(|f| f.cols.len()))
    }

    /// The fit of occupied `k`: borrowed in memory, else read or made.
    pub fn get(&self, k: usize) -> Result<OrbitalFit<'_>, FerricError> {
        let frame = &self.frames[k];
        let shape = (frame.rows, frame.cols.len());
        let x = match self.store.memory_row(k) {
            Some(row) => ArrayView2::from_shape(shape, row).map(CowArray::from),
            None => Array2::from_shape_vec(shape, self.store.row_vec(k)?).map(CowArray::from),
        };
        let x = x.map_err(|e| FerricError::General(format!("local fit of occupied {k}: {e}")))?;
        Ok(OrbitalFit { frame, x })
    }
}

/// The positions of the virtuals `want` in `cols`, `usize::MAX` for those that are
/// not there.
fn positions(cols: &[usize], want: &[usize]) -> Vec<usize> {
    let mut at = vec![usize::MAX; cols.iter().max().map_or(0, |&a| a + 1)];
    cols.iter().enumerate().for_each(|(r, &a)| at[a] = r);
    let of = |a: &usize| at.get(*a).copied().unwrap_or(usize::MAX);
    want.iter().map(of).collect()
}

/// `g (g V g + u V_0)⁻¹ g b`. The diagonal shell blocks of the matrix are those of
/// `V`, because `g² + u = 1`.
fn solve(
    mut v: Array2<f64>,
    dims: &[usize],
    domain: &FitDomain,
    mut b: Array2<f64>,
    k: usize,
) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::{CholeskyInto, Diag, SolveTriangularInto, UPLO};
    let failed = |what: &str, e: ndarray_linalg::error::LinalgError| {
        FerricError::General(format!("local fit of occupied {k}: {what}: {e}"))
    };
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
    let scale = |b: &mut Array2<f64>| {
        for (mut row, &(_, g)) in b.rows_mut().into_iter().zip(&of) {
            row.mapv_inplace(|x| g * x);
        }
    };
    scale(&mut b);
    let l = v
        .cholesky_into(UPLO::Lower)
        .map_err(|e| failed("Cholesky of the metric", e))?;
    for mut b in b.axis_chunks_iter_mut(Axis(1), SOLVE_COLUMNS) {
        let y = l
            .solve_triangular_into(UPLO::Lower, Diag::NonUnit, b.to_owned())
            .map_err(|e| failed("forward solve", e))?;
        let x = l
            .t()
            .solve_triangular_into(UPLO::Upper, Diag::NonUnit, y)
            .map_err(|e| failed("back solve", e))?;
        b.assign(&x);
    }
    scale(&mut b);
    Ok(b)
}

/// The partners made at once with the columns gathered for one occupied.
pub(crate) const PARTNERS: usize = 8;

/// `J_ij[a, b]` from the fits of `i` and of its `partners` j, side by side. The
/// residual of `i` must cover the shells of the partners outside the domain of `i`.
pub fn partner_integrals(
    inputs: &dyn FitInputs,
    (i, partners): (&OrbitalFit<'_>, &[&OrbitalFit<'_>]),
    (a, b): (&[usize], &[usize]),
) -> Result<Array2<f64>, FerricError> {
    let (dims, nb) = (inputs.shell_dims(), b.len());
    let (shells, fits) = (&i.frame.domain.shells, |p: &usize| i.frame.fits(*p));
    let at_a = positions(&i.frame.cols, a);
    let left = i.gather(dims, shells, &at_a);
    let mut out = Array2::<f64>::zeros((a.len(), partners.len() * nb));
    for (j, mut g) in partners
        .iter()
        .zip(out.axis_chunks_iter_mut(Axis(1), nb.max(1)))
    {
        let at_b = positions(&j.frame.cols, b);
        let mut right = Array2::<f64>::zeros((left.nrows(), nb));
        inputs.integrals(j.frame.k, (shells, b), right.view_mut())?;
        add_penalty(&mut right, dims, (i, j), &at_b);
        general_mat_mul(1.0, &left.t(), &right, 0.0, &mut g);
        drop(right);
        let of_j = j.frame.domain.shells.iter().copied();
        let outside: Vec<usize> = of_j.filter(|p| !fits(p)).collect();
        if !outside.is_empty() {
            let left = i.gather(dims, &outside, &at_a);
            let right = j.gather(dims, &outside, &at_b);
            general_mat_mul(1.0, &left.t(), &right, 1.0, &mut g);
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

impl TileSource for FitTiles<'_> {
    fn row(
        &self,
        k: usize,
        partners: Range<usize>,
        (a, b): (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        let mut out = Array2::<f64>::zeros((a.len(), partners.len() * b.len()));
        let own = self.fits.get(k)?;
        let later: Vec<usize> = partners.collect();
        for (w, js) in later.chunks(PARTNERS).enumerate() {
            let others = js
                .iter()
                .map(|&j| (j != k).then(|| self.fits.get(j)).transpose())
                .collect::<Result<Vec<_>, _>>()?;
            let others: Vec<_> = others.iter().map(|o| o.as_ref().unwrap_or(&own)).collect();
            let mut g = partner_integrals(self.inputs, (&own, &others), (a, b))?;
            g.mapv_inplace(|x| self.scale * x);
            let first = w * PARTNERS * b.len();
            out.slice_mut(s![.., first..first + g.ncols()]).assign(&g);
        }
        Ok(out)
    }

    /// The columns gathered for one occupied, those for one partner twice, the
    /// integrals of one product and the result.
    fn row_bytes(&self, partners: usize, block: usize) -> usize {
        let (rows, _) = self.fits.largest();
        let once = partners.min(PARTNERS);
        8 * block * (3 * rows + (once + partners) * block)
    }

    fn gathered(
        &self,
        occupieds: &[usize],
        virtuals: &[usize],
    ) -> Result<Option<Box<dyn TileSource + '_>>, FerricError> {
        Ok(Some(Box::new(GatheredTiles {
            of: self,
            inputs: self.inputs.gathered(occupieds, virtuals)?,
            fits: self.fits.picked(occupieds, virtuals)?,
        })))
    }

    /// The copies, and one whole fit with what makes it.
    fn gathered_bytes(&self, occupieds: usize, n: usize) -> usize {
        let one = |f: &FitFrame| 8 * f.rows * f.cols.len().min(n);
        let copy = self.fits.frames.iter().map(one).max().unwrap_or(0);
        occupieds * copy
            + self.fits.width.per_worker_bytes
            + self.inputs.gathered_bytes(occupieds, n)
    }
}

/// [`FitTiles`] on the columns of one tile: the products then read whole rows.
struct GatheredTiles<'a> {
    of: &'a FitTiles<'a>,
    inputs: Option<Box<dyn FitInputs + 'a>>,
    fits: FitStore<'static>,
}

impl GatheredTiles<'_> {
    fn tiles(&self) -> FitTiles<'_> {
        FitTiles {
            inputs: self.inputs.as_deref().unwrap_or(self.of.inputs),
            fits: &self.fits,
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
