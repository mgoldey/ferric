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
use ferric_core::exec::Exec;
use ferric_core::FerricError;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, Axis};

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
    /// virtuals `cols`; a virtual it has no integrals for is a zero column.
    fn integrals(&self, k: usize, p: &[usize], cols: &[usize]) -> Result<Array2<f64>, FerricError>;
}

/// Functions of the shells `of`.
fn functions(dims: &[usize], of: &[usize]) -> usize {
    of.iter().map(|&p| dims[p]).sum()
}

/// Rows of a list of shells, each with its functions in one run.
#[derive(Debug, Clone)]
struct ShellRows {
    /// The first row of each global shell; `usize::MAX` for those not listed.
    first: Vec<usize>,
    x: Array2<f64>,
}

impl ShellRows {
    fn new(dims: &[usize], shells: &[usize], x: Array2<f64>) -> Self {
        let mut first = vec![usize::MAX; dims.len()];
        let mut row = 0;
        for &p in shells {
            first[p] = row;
            row += dims[p];
        }
        assert_eq!(row, x.nrows(), "one row per function of the shells");
        Self { first, x }
    }

    fn has(&self, p: usize) -> bool {
        self.first[p] != usize::MAX
    }

    /// The rows of the shells `of` (all listed) and the columns `at`; a column
    /// `usize::MAX` is zero.
    fn gather(&self, dims: &[usize], of: &[usize], at: &[usize]) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((functions(dims, of), at.len()));
        let rows = of.iter().flat_map(|&p| {
            debug_assert!(self.has(p), "shell {p} is not listed");
            self.first[p]..self.first[p] + dims[p]
        });
        for (mut out, row) in out.rows_mut().into_iter().zip(rows) {
            let x = self.x.row(row);
            for (out, &c) in out.iter_mut().zip(at) {
                if c != usize::MAX {
                    *out = x[c];
                }
            }
        }
        out
    }
}

/// The fit of one occupied: its coefficients, and its residual on the shells its
/// partners have and it has not.
#[derive(Debug, Clone)]
pub struct OrbitalFit {
    k: usize,
    pub domain: FitDomain,
    /// The virtuals of the columns, ascending.
    cols: Vec<usize>,
    c: ShellRows,
    /// `u/(1−u) V_PP` of the shells of the window, `None` for the whole ones.
    phi: Vec<Option<Array2<f64>>>,
    r: ShellRows,
}

/// The positions of the virtuals `want` in `cols` (ascending), `usize::MAX` for
/// those that are not there.
fn positions(cols: &[usize], want: &[usize]) -> Vec<usize> {
    want.iter()
        .map(|a| cols.binary_search(a).unwrap_or(usize::MAX))
        .collect()
}

impl OrbitalFit {
    /// Fit occupied `k` on `domain` for the virtuals `cols`, with its residual on
    /// the shells `rest`, which must not be in the domain.
    pub fn new(
        inputs: &dyn FitInputs,
        k: usize,
        domain: FitDomain,
        cols: Vec<usize>,
        rest: &[usize],
    ) -> Result<Self, FerricError> {
        if domain.shells.is_empty() {
            return Err(FerricError::General(format!(
                "local fit: no aux function lies near occupied {k}; raise the fit radius"
            )));
        }
        let dims = inputs.shell_dims();
        let v = inputs.metric(&domain.shells, &domain.shells)?;
        let phi = penalties(&v, dims, &domain);
        let c = solve(
            v,
            dims,
            &domain,
            inputs.integrals(k, &domain.shells, &cols)?,
            k,
        )?;
        let mut r = inputs.integrals(k, rest, &cols)?;
        if !rest.is_empty() {
            let v = inputs.metric(rest, &domain.shells)?;
            general_mat_mul(-1.0, &v, &c, 1.0, &mut r);
        }
        let c = ShellRows::new(dims, &domain.shells, c);
        let r = ShellRows::new(dims, rest, r);
        debug_assert!(rest.iter().all(|&p| !c.has(p)), "a residual inside the fit");
        Ok(Self {
            k,
            domain,
            cols,
            c,
            phi,
            r,
        })
    }

    /// Bytes of the coefficients and the residual.
    pub fn bytes(&self) -> usize {
        8 * (self.c.x.len() + self.r.x.len())
    }

    /// Bytes [`OrbitalFit::new`] holds at most beside what it returns, for `n`
    /// functions in the domain, `rest` in the residual and `cols` virtuals: the
    /// metric with its factor and transpose, or the metric rows of the residual.
    pub fn scratch_bytes(n: usize, rest: usize, cols: usize) -> usize {
        let solve = 2 * n * n + 2 * n * cols.min(SOLVE_COLUMNS) + n * cols;
        8 * solve.max(rest * n)
    }
}

/// The penalty blocks `u/(1−u) V_PP`, from the metric `v` on the domain.
fn penalties(v: &Array2<f64>, dims: &[usize], domain: &FitDomain) -> Vec<Option<Array2<f64>>> {
    let mut row = 0;
    domain
        .shells
        .iter()
        .zip(&domain.u)
        .map(|(&p, &u)| {
            let at = row..row + dims[p];
            row = at.end;
            (u > 0.0).then(|| v.slice(s![at.clone(), at]).mapv(|x| u / (1.0 - u) * x))
        })
        .collect()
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

/// `J_ij[a, b]` from the fits of `i` and `j`. The residual of `i` must cover the
/// shells of `j` outside the domain of `i`.
pub fn pair_integrals(
    inputs: &dyn FitInputs,
    (i, j): (&OrbitalFit, &OrbitalFit),
    (a, b): (&[usize], &[usize]),
) -> Result<Array2<f64>, FerricError> {
    let dims = inputs.shell_dims();
    let (at_a, at_b) = (positions(&i.cols, a), positions(&j.cols, b));
    let left = i.c.gather(dims, &i.domain.shells, &at_a);
    let mut right = inputs.integrals(j.k, &i.domain.shells, b)?;
    add_penalty(&mut right, dims, i, j, &at_b);
    let mut g = left.t().dot(&right);
    drop((left, right));
    let of_j = j.domain.shells.iter().copied();
    let outside: Vec<usize> = of_j.filter(|&p| !i.c.has(p)).collect();
    if !outside.is_empty() {
        let left = i.r.gather(dims, &outside, &at_a);
        let right = j.c.gather(dims, &outside, &at_b);
        general_mat_mul(1.0, &left.t(), &right, 1.0, &mut g);
    }
    Ok(g)
}

/// Add `Φ_i c_j` to `x`, whose rows are the domain of `i`.
fn add_penalty(
    x: &mut Array2<f64>,
    dims: &[usize],
    i: &OrbitalFit,
    j: &OrbitalFit,
    at_b: &[usize],
) {
    let mut row = 0;
    for (&p, phi) in i.domain.shells.iter().zip(&i.phi) {
        let rows = row..row + dims[p];
        row = rows.end;
        if let Some(phi) = phi.as_ref().filter(|_| j.c.has(p)) {
            let c = j.c.gather(dims, &[p], at_b);
            general_mat_mul(1.0, phi, &c, 1.0, &mut x.slice_mut(s![rows, ..]));
        }
    }
}

/// The integrals of every pair on a tile of virtuals, from the fits of all
/// occupieds. Pair `(k, j)` is always made as `k ≤ j`, so the residual of an
/// occupied has to cover the later ones only.
pub struct FitTiles<'a> {
    pub inputs: &'a dyn FitInputs,
    pub fits: &'a [OrbitalFit],
    pub scale: f64,
}

impl FitTiles<'_> {
    /// `scale · J_kj[a, b]` in any order of the pair.
    pub(crate) fn block(
        &self,
        (k, j): (usize, usize),
        (a, b): (&[usize], &[usize]),
    ) -> Result<Array2<f64>, FerricError> {
        let of = |k: usize, j: usize, at| {
            pair_integrals(self.inputs, (&self.fits[k], &self.fits[j]), at)
        };
        let g = match k <= j {
            true => of(k, j, (a, b))?,
            false => of(j, k, (b, a))?.reversed_axes(),
        };
        Ok(g * self.scale)
    }
}

impl TileSource for FitTiles<'_> {
    /// One task per occupied `k`. On a tile with `a = b` the blocks below the
    /// diagonal are the transposes of those above it.
    fn fill(
        &self,
        a: &[usize],
        b: &[usize],
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), FerricError> {
        let (na, nb) = (a.len(), b.len());
        let square = std::ptr::eq(a, b);
        let jobs: Vec<(usize, ArrayViewMut2<'_, f64>)> = out
            .axis_chunks_iter_mut(Axis(0), na.max(1))
            .enumerate()
            .collect();
        Exec::kernel().try_tiles_into(jobs, |(k, mut out)| {
            let first = if square { k } else { 0 };
            (first..self.fits.len()).try_for_each(|j| {
                let g = self.block((k, j), (a, b))?;
                out.slice_mut(s![.., j * nb..(j + 1) * nb]).assign(&g);
                Ok::<(), FerricError>(())
            })
        })?;
        if square {
            for r in 0..out.nrows() {
                for c in 0..(r / na) * na {
                    out[(r, c)] = out[(c, r)];
                }
            }
        }
        Ok(())
    }
}

/// [`FitInputs`] of a metric and a three-index tensor `(naux, no·nv)` in memory.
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

    fn integrals(&self, k: usize, p: &[usize], cols: &[usize]) -> Result<Array2<f64>, FerricError> {
        let rows = self.rows(p);
        Ok(Array2::from_shape_fn((rows.len(), cols.len()), |(r, c)| {
            self.b[(rows[r], k * self.nv + cols[c])]
        }))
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

        fn fits(&self, window: FitWindow) -> Vec<OrbitalFit> {
            let of = |(k, &centre): (usize, &[f64; 3])| {
                let domain = FitDomain::new(centre, &self.points, window);
                let rest: Vec<usize> = (0..DIMS.len())
                    .filter(|p| !domain.shells.contains(p))
                    .collect();
                OrbitalFit::new(&self.inputs(), k, domain, (0..NV).collect(), &rest).unwrap()
            };
            self.centres.iter().enumerate().map(of).collect()
        }

        fn pair(&self, fits: &[OrbitalFit], i: usize, j: usize) -> Array2<f64> {
            let all: Vec<usize> = (0..NV).collect();
            pair_integrals(&self.inputs(), (&fits[i], &fits[j]), (&all, &all)).unwrap()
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
        fn dense_c(&self, fit: &OrbitalFit) -> Array2<f64> {
            let mut c = Array2::zeros((self.v.nrows(), NV));
            for &p in &fit.domain.shells {
                let to = self.offsets[p]..self.offsets[p] + DIMS[p];
                let at = fit.c.first[p]..fit.c.first[p] + DIMS[p];
                c.slice_mut(s![to, ..]).assign(&fit.c.x.slice(s![at, ..]));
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
        let in_window = |f: &OrbitalFit| f.phi.iter().flatten().count();
        assert!(fits.iter().all(|f| in_window(f) > 0));
        assert!(fits.iter().any(|f| f.domain.shells.len() < DIMS.len()));
        for i in 0..NO {
            for j in 0..NO {
                let (ci, cj) = (c.dense_c(&fits[i]), c.dense_c(&fits[j]));
                let want =
                    ci.t().dot(&c.b_of(j)) + c.b_of(i).t().dot(&cj) - ci.t().dot(&c.v).dot(&cj);
                assert!(off(&c.pair(&fits, i, j), &want) < 1e-11, "({i}, {j})");
            }
            let residual = &c.b_of(i) - &c.v.dot(&c.dense_c(&fits[i]));
            for (x, (&p, &u)) in fits[i]
                .domain
                .shells
                .iter()
                .zip(&fits[i].domain.u)
                .enumerate()
            {
                let rows = c.offsets[p]..c.offsets[p] + DIMS[p];
                let at = residual.slice(s![rows, ..]).to_owned();
                let want = match &fits[i].phi[x] {
                    None => Array2::zeros(at.dim()),
                    Some(phi) => phi.dot(&fits[i].c.gather(&DIMS, &[p], &[0, 1, 2, 3])),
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
        let part = pair_integrals(&c.inputs(), (&fits[0], &fits[1]), (&[1, 3], &[0, 2])).unwrap();
        let want = whole.select(Axis(0), &[1, 3]).select(Axis(1), &[0, 2]);
        assert!(off(&part, &want) < 1e-13);
        assert_eq!(positions(&[1, 4], &[0, 1, 4]), [usize::MAX, 0, 1]);
    }

    /// The tiles hold the integrals of every ordered pair.
    #[test]
    fn tiles_hold_every_ordered_pair() {
        let c = case();
        let fits = c.fits(LOCAL);
        let inputs = c.inputs();
        let tiles = FitTiles {
            inputs: &inputs,
            fits: &fits,
            scale: 2.0,
        };
        let (a, b): (&[usize], &[usize]) = (&[0, 2], &[1, 3]);
        for (a, b) in [(a, b), (a, a)] {
            let mut out = Array2::zeros((NO * a.len(), NO * b.len()));
            tiles.fill(a, b, out.view_mut()).unwrap();
            for k in 0..NO {
                for j in 0..NO {
                    let rows = k * a.len()..(k + 1) * a.len();
                    let cols = j * b.len()..(j + 1) * b.len();
                    let got = out.slice(s![rows, cols]).to_owned();
                    let want = c.pair(&fits, k, j).select(Axis(0), a).select(Axis(1), b) * 2.0;
                    assert!(off(&got, &want) < 1e-11, "({k}, {j})");
                }
            }
        }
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
