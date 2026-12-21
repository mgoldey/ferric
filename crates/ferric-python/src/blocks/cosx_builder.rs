//! `AoIntegrals.cosx_builder(...)`: a COSX exchange builder that keeps its
//! grid and per-grid data between calls, from [`ferric_scf::cosx_k::CosxK`].

use super::grid_lr::PyGridLrCoulomb;
use super::jk_general::{checked_densities, shaped, Hermi};
use super::{make_err, PyAoIntegrals};
use ferric_core::parallel::ParallelContext;
use ferric_scf::cosx_k::{CosxConfig, CosxK};
use ferric_scf::fock::KBuilder;
use ndarray::Array2;
use numpy::{PyArray1, PyArrayDyn, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use std::sync::Mutex;

/// COSX exchange builder from `AoIntegrals.cosx_builder(...)`: the grid, the
/// pair bounds, the overlap fit's factor and the AO values on the grid are
/// built once; `k(D)` is `AoIntegrals.cosx_k(D, ...)` without rebuilding
/// them.
#[pyclass(frozen)]
#[pyo3(name = "CosxK")]
pub(super) struct PyCosxK {
    // Field order is drop order: the builder borrows from `ctx` and from the
    // molecule and basis inside `_owner`, so it goes first.
    inner: Mutex<CosxK<'static>>,
    /// Phase seconds summed over the builds of the last `k` call:
    /// total, ao_eval, kernel, blas, fit.
    last: Mutex<[f64; 5]>,
    npts: usize,
    nao: usize,
    desc: String,
    _ctx: Box<ParallelContext>,
    _owner: Py<PyAoIntegrals>,
}

impl PyCosxK {
    /// Build the grid and per-grid data for `this` (the object inside `owner`).
    pub(super) fn build(
        py: Python<'_>,
        owner: Py<PyAoIntegrals>,
        this: &PyAoIntegrals,
        cfg: CosxConfig,
        cache_bytes: usize,
        label: String,
    ) -> PyResult<Self> {
        let ctx = Box::new(ParallelContext::default());
        // SAFETY: the three referents outlive the builder. `ctx` is a heap
        // allocation owned by the returned struct, whose address does not
        // change when the struct moves; `this.mol` and `this.prep` live in
        // the `AoIntegrals` object that `_owner` keeps alive (a `frozen`
        // pyclass: its fields are never moved or mutated). `inner` is the
        // first field, so it drops before both.
        let (ctx_ref, mol, prep): (
            &'static ParallelContext,
            &'static ferric_core::mol::Molecule,
            &'static ferric_integrals::basis_bridge::PreparedBasis,
        ) = unsafe {
            (
                &*(ctx.as_ref() as *const ParallelContext),
                &*(&this.mol as *const _),
                &*(&this.prep as *const _),
            )
        };
        let desc = format!("CosxK(nao={}, grid={label})", prep.nbasis());
        let nao = prep.nbasis();
        let mut ck = py
            .allow_threads(|| CosxK::new(ctx_ref, mol, prep, cfg, 0))
            .map_err(make_err)?;
        ck.set_basis_cache_bytes(cache_bytes);
        Ok(Self {
            npts: ck.npts(),
            nao,
            desc,
            inner: Mutex::new(ck),
            last: Mutex::new([0.0; 5]),
            _ctx: ctx,
            _owner: owner,
        })
    }
}

#[pymethods]
impl PyCosxK {
    /// Number of AO basis functions.
    #[getter]
    fn nao(&self) -> usize {
        self.nao
    }
    /// Number of points in the exchange grid.
    #[getter]
    fn npts(&self) -> usize {
        self.npts
    }
    /// Bytes of AO values on the grid held for reuse (0 before the first
    /// `k`, at most `cache_gb`).
    #[getter]
    fn cache_bytes(&self) -> usize {
        self.lock().basis_cache_bytes()
    }
    /// Seconds spent in the last `k` call's phases, summed over the builds
    /// of that call, as a dict (`total`, `ao_eval`, `kernel` = A-build,
    /// `blas`, `fit`). All zero before the first call and for a call that
    /// built nothing (a zero density, an empty stack).
    #[getter]
    fn last_timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let t = *self.last.lock().unwrap_or_else(|e| e.into_inner());
        let d = pyo3::types::PyDict::new(py);
        for (name, v) in ["total", "ao_eval", "kernel", "blas", "fit"].iter().zip(t) {
            d.set_item(name, v)?;
        }
        Ok(d)
    }
    /// Exchange `K` of a symmetric AO density `(nao, nao)`, or of a stack
    /// `(k, nao, nao)` (one build per density, the grid shared), in the same
    /// shape. Equals `AoIntegrals.cosx_k(D, ...)` with this builder's
    /// settings bit for bit. `unit_scale` (default False) builds
    /// `s * K(D / s)`, `s = max|D|` (homogeneous in `D`; see `cosx_k`).
    #[pyo3(signature = (density, *, unit_scale=false))]
    fn k<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArrayDyn<'py, f64>,
        unit_scale: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let ds = checked_densities(density, self.nao, Hermi::General)?;
        for d in &ds.mats {
            check_symmetric(d)?;
        }
        let n = self.nao;
        let ks = py
            .allow_threads(|| -> Result<Vec<Array2<f64>>, ferric_core::FerricError> {
                let mut ck = self.lock();
                let mut sum = [0.0; 5];
                let ks = ds
                    .mats
                    .iter()
                    .map(|d| {
                        let k = build_one(&mut ck, d, unit_scale)?;
                        // A zero density under unit scaling builds nothing, so
                        // `last_timings` of the builder is stale: skip it.
                        if !unit_scale || d.iter().any(|&x| x != 0.0) {
                            let t = ck.last_timings();
                            for (s, v) in sum.iter_mut().zip([
                                t.total_s,
                                t.ao_eval_s,
                                t.a_build_s,
                                t.blas_s,
                                t.fit_s,
                            ]) {
                                *s += v;
                            }
                        }
                        Ok(k)
                    })
                    .collect::<Result<Vec<_>, ferric_core::FerricError>>()?;
                *self.last.lock().unwrap_or_else(|e| e.into_inner()) = sum;
                Ok(ks)
            })
            .map_err(make_err)?;
        Ok(shaped(py, ks, n, ds.stacked))
    }
    fn __repr__(&self) -> String {
        self.desc.clone()
    }
}

impl PyCosxK {
    fn lock(&self) -> std::sync::MutexGuard<'_, CosxK<'static>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// One K build, unit-scaled or at the density's absolute scale.
pub(super) fn build_one(
    ck: &mut CosxK<'_>,
    d: &Array2<f64>,
    unit_scale: bool,
) -> Result<Array2<f64>, ferric_core::FerricError> {
    let n = d.nrows();
    let mut k = Array2::<f64>::zeros((n, n));
    if unit_scale {
        ck.build_unit_scaled(d, &mut k)?;
    } else {
        ck.build(d, &mut k)?;
    }
    Ok(k)
}

/// Split grid points into spatially compact batches of at most `max_points`
/// by recursive bisection along the longest box axis: the batches of the XC
/// quadrature and of `cosx_builder(spatial_blocks=True)`. `points` is (n, 3);
/// returns ascending index arrays, each index in exactly one batch and every
/// batch but the last full. Depends on the coordinates only.
#[pyfunction]
fn partition_points<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    max_points: usize,
) -> PyResult<Vec<Bound<'py, PyArray1<u32>>>> {
    let p = points.as_array();
    if p.ncols() != 3 || p.iter().any(|x| !x.is_finite()) {
        return Err(crate::errors::input_err(format!(
            "points must be finite with shape (n, 3), got {:?}",
            p.dim()
        )));
    }
    if max_points == 0 {
        return Err(crate::errors::input_err("max_points must be at least 1"));
    }
    let xyz: Vec<[f64; 3]> = p.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let parts = py.allow_threads(|| ferric_dft::xc_batch::partition_points(&xyz, max_points));
    Ok(parts
        .into_iter()
        .map(|v| PyArray1::from_vec(py, v))
        .collect())
}

/// Register `partition_points`, and `GridLrCoulomb` and `CosxK` (the two
/// builder objects `AoIntegrals` hands out), so the parent's `register` stays
/// one call.
pub(super) fn register_builders(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGridLrCoulomb>()?;
    m.add_class::<PyCosxK>()?;
    m.add_function(wrap_pyfunction!(partition_points, m)?)
}

/// `cosx_k`'s symmetry check: `max|D - D^T| <= 1e-10 * max(1, max|D|)`.
pub(super) fn check_symmetric(d: &Array2<f64>) -> PyResult<()> {
    let scale = d.iter().fold(0.0_f64, |m, x| m.max(x.abs())).max(1.0);
    if (d - &d.t()).iter().any(|x| x.abs() > 1e-10 * scale) {
        return Err(crate::errors::input_err(
            "density must be symmetric (COSX symmetrizes K)",
        ));
    }
    Ok(())
}
