//! Python binding of real-time propagation (`run_rt_tddft`): the converged
//! closed-shell reference, then `ferric_rt::run_rt`, the code the CLI kind
//! `rt-tddft` runs. Atomic units throughout.

use super::*;
use crate::reference_file::{solve_ks_ladder_reference, solve_rhf_reference};
use crate::system::prepare;
use ferric_core::certificate::Certificate;
use ferric_core::parallel::ParallelContext;
use ferric_rt::{
    default_damping, rt_certificate, run_rt, run_rt_with_cubes, uniform_omegas, DensityCubes,
    ExternalField, Pulse, PulseSettings, RtConfig, RtResult, RtSystem, DEFAULT_N_OMEGA,
    DEFAULT_OMEGA_MAX,
};
use numpy::{PyArray1, PyArray2};
use pyo3::types::PyDict;

/// Add `run_rt_tddft` and `RtResult` to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRtResult>()?;
    m.add_function(wrap_pyfunction!(run_rt_tddft, m)?)
}

/// Result of `run_rt_tddft`: `n_steps + 1` samples from `t = 0` (after the
/// kick, if there is one).
#[pyclass(frozen)]
#[pyo3(name = "RtResult")]
pub(crate) struct PyRtResult {
    rt: RtResult,
    /// Energy of the SCF the propagation starts from.
    #[pyo3(get)]
    scf_energy: f64,
    certificate_data: Certificate,
}

/// `(n_samples, 3)` from the samples.
fn rows<'py>(py: Python<'py>, v: &[[f64; 3]]) -> Bound<'py, PyArray2<f64>> {
    let a = ndarray::Array2::from_shape_fn((v.len(), 3), |(k, q)| v[k][q]);
    PyArray2::from_owned_array(py, a)
}

#[pymethods]
impl PyRtResult {
    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.rt.times)
    }
    /// Total dipole moment about the coordinate origin, `(n_samples, 3)`.
    #[getter]
    fn dipole<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows(py, &self.rt.dipole)
    }
    /// Energy without the field interaction, nuclear repulsion included.
    #[getter]
    fn energy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.rt.energy)
    }
    /// The applied field, `(n_samples, 3)`; a delta kick is not sampled.
    #[getter]
    fn field<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows(py, &self.rt.field)
    }
    /// Electron count `Tr[D S]`.
    #[getter]
    fn electrons<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.rt.electrons)
    }
    /// Largest element of `(C'C - 1)`.
    #[getter]
    fn idempotency_error<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.rt.idempotency_error)
    }
    /// Fock builds spent on the midpoint iterations.
    #[getter]
    fn midpoint_builds(&self) -> usize {
        self.rt.midpoint_builds
    }
    /// `(time, path)` of each density cube file, in time order.
    #[getter]
    fn density_cubes(&self) -> Vec<(f64, String)> {
        self.rt.density_cubes.clone()
    }
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    /// Absorption spectrum of a delta-kick run along the kick: `(omega,
    /// polarizability, strength)` arrays. `damping` defaults to 4 / (total
    /// time).
    #[pyo3(signature = (damping=None, omega_max=DEFAULT_OMEGA_MAX, n_omega=DEFAULT_N_OMEGA))]
    #[allow(clippy::type_complexity)]
    fn spectrum<'py>(
        &self,
        py: Python<'py>,
        damping: Option<f64>,
        omega_max: f64,
        n_omega: usize,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<num_complex::Complex64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let damping = damping
            .unwrap_or_else(|| default_damping(self.rt.times.last().copied().unwrap_or(0.0)));
        ferric_rt::check_spectrum_settings(damping, omega_max, n_omega)
            .map_err(|e| crate::errors::input_err(format!("spectrum: {e}")))?;
        let points = self
            .rt
            .spectrum(damping, &uniform_omegas(omega_max, n_omega))
            .map_err(make_err)?;
        Ok((
            PyArray1::from_vec(py, points.iter().map(|p| p.omega).collect()),
            PyArray1::from_vec(py, points.iter().map(|p| p.polarizability).collect()),
            PyArray1::from_vec(py, points.iter().map(|p| p.strength).collect()),
        ))
    }
    fn __repr__(&self) -> String {
        format!(
            "RtResult(n_samples={}, t_final={:.3}, midpoint_builds={})",
            self.rt.times.len(),
            self.rt.times.last().copied().unwrap_or(0.0),
            self.rt.midpoint_builds
        )
    }
}

/// The keywords of `run_rt_tddft` after `functional`, read from `**kwargs`.
struct Keywords {
    field: String,
    direction: (f64, f64, f64),
    pulse: PulseSettings,
    dt: f64,
    n_steps: usize,
    midpoint_tol: f64,
    midpoint_max_iter: usize,
    cubes: Option<DensityCubes>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    grid_radial: Option<usize>,
    grid_angular: Option<usize>,
    grid_prune: Option<String>,
    grid_weight_cut: Option<f64>,
    grid_partition: Option<String>,
    point_charges: Option<Vec<(f64, f64, f64, f64)>>,
}

/// Remove `name` from `kwargs` and convert it; `None` when it was not passed.
/// A value of the wrong type is a `TypeError` naming the keyword.
fn take<'py, T: pyo3::conversion::FromPyObjectOwned<'py>>(
    kwargs: &Bound<'py, PyDict>,
    name: &str,
) -> PyResult<Option<T>> {
    let Some(value) = kwargs.get_item(name)? else {
        return Ok(None);
    };
    kwargs.del_item(name)?;
    value.extract::<T>().map(Some).map_err(|e| {
        let e: PyErr = e.into();
        let py = kwargs.py();
        if e.is_instance_of::<pyo3::exceptions::PyTypeError>(py) {
            pyo3::exceptions::PyTypeError::new_err(format!("argument '{name}': {}", e.value(py)))
        } else {
            e
        }
    })
}

/// The density cube settings; `None` without `density_cubes`.
fn density_cubes(d: &Bound<'_, PyDict>) -> PyResult<Option<DensityCubes>> {
    let prefix = take::<Option<std::path::PathBuf>>(d, "density_cubes")?.flatten();
    let every = take::<Option<usize>>(d, "density_every")?.flatten();
    let spacing = take::<Option<f64>>(d, "cube_spacing")?.flatten();
    let margin = take::<Option<f64>>(d, "cube_margin")?.flatten();
    let Some(prefix) = prefix else {
        if every.is_some() || spacing.is_some() || margin.is_some() {
            return Err(crate::errors::input_err(
                "run_rt_tddft: density_every, cube_spacing and cube_margin need density_cubes",
            ));
        }
        return Ok(None);
    };
    let mut cubes = DensityCubes::new(prefix.to_string_lossy());
    cubes.every = every.unwrap_or(cubes.every);
    cubes.spacing = spacing.unwrap_or(cubes.spacing);
    cubes.margin = margin.unwrap_or(cubes.margin);
    Ok(Some(cubes))
}

impl Keywords {
    /// The keywords with their defaults; any other keyword is a `TypeError`.
    fn read(kwargs: Option<&Bound<'_, PyDict>>, py: Python<'_>) -> PyResult<Self> {
        let d = match kwargs {
            Some(k) => k.copy()?,
            None => PyDict::new(py),
        };
        let defaults = RtConfig::default();
        let keywords = Self {
            field: take(&d, "field")?.unwrap_or_else(|| "kick".to_string()),
            direction: take(&d, "direction")?.unwrap_or((0.0, 0.0, 1.0)),
            pulse: PulseSettings {
                strength: take(&d, "strength")?.flatten(),
                amplitude: take(&d, "amplitude")?.flatten(),
                omega: take(&d, "omega")?.flatten(),
                center: take(&d, "center")?.flatten(),
                width: take(&d, "width")?.flatten(),
                phase: take(&d, "phase")?.flatten(),
            },
            dt: take(&d, "dt")?.unwrap_or(defaults.dt),
            n_steps: take(&d, "n_steps")?.unwrap_or(defaults.n_steps),
            midpoint_tol: take(&d, "midpoint_tol")?.unwrap_or(defaults.midpoint_tol),
            midpoint_max_iter: take(&d, "midpoint_max_iter")?.unwrap_or(defaults.midpoint_max_iter),
            cubes: density_cubes(&d)?,
            scf_max_iter: take(&d, "scf_max_iter")?.flatten(),
            scf_energy_conv: take(&d, "scf_energy_conv")?.flatten(),
            scf_density_conv: take(&d, "scf_density_conv")?.flatten(),
            grid_radial: take(&d, "grid_radial")?.flatten(),
            grid_angular: take(&d, "grid_angular")?.flatten(),
            grid_prune: take(&d, "grid_prune")?.flatten(),
            grid_weight_cut: take(&d, "grid_weight_cut")?.flatten(),
            grid_partition: take(&d, "grid_partition")?.flatten(),
            point_charges: take(&d, "point_charges")?.flatten(),
        };
        if let Some(name) = d.keys().iter().next() {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "run_rt_tddft() got an unexpected keyword argument '{name}'"
            )));
        }
        Ok(keywords)
    }

    fn sets_a_grid(&self) -> bool {
        self.grid_radial.is_some()
            || self.grid_angular.is_some()
            || self.grid_prune.is_some()
            || self.grid_weight_cut.is_some()
            || self.grid_partition.is_some()
    }
}

/// Real-time Hartree-Fock or Kohn-Sham propagation of a closed-shell molecule
/// with fixed nuclei, from its own SCF ground state.
///
/// `functional` as in `run_dft` (LDA, GGA or global hybrid; `None` is
/// Hartree-Fock). The other arguments are keywords. `field` is `"kick"`
/// (`strength`, default 1e-3), `"cw"` (`amplitude`, `omega`, `phase`),
/// `"gaussian"` (also `center`, `width`) or `"off"`, polarized along
/// `direction`. `dt` (0.05), `n_steps` (1000), `midpoint_tol` (1e-9) and
/// `midpoint_max_iter` (50) set the propagation; `scf_max_iter`,
/// `scf_energy_conv`, `scf_density_conv`, the `grid_*` settings and
/// `point_charges` are as in `run_dft`. Exact four-centre J and K.
/// `density_cubes` (a path prefix) writes the electron density of every
/// `density_every`-th step (20) to a cube file while the run goes on, on a grid
/// of `cube_spacing` (0.3) and `cube_margin` (4.0) Bohr.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, functional=None, **kwargs))]
pub(crate) fn run_rt_tddft(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    functional: Option<&str>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyRtResult> {
    let k = Keywords::read(kwargs, py)?;
    let input =
        |e: ferric_core::FerricError| crate::errors::input_err(format!("run_rt_tddft: {e}"));
    let pulse = Pulse::from_settings(&k.field, k.pulse).map_err(input)?;
    let (x, y, z) = k.direction;
    let (dt, n_steps) = (k.dt, k.n_steps);
    let rt = RtConfig {
        dt,
        n_steps,
        field: ExternalField::new(pulse, [x, y, z]).map_err(input)?,
        midpoint_tol: k.midpoint_tol,
        midpoint_max_iter: k.midpoint_max_iter,
    };
    if !(dt.is_finite() && dt > 0.0) || n_steps == 0 {
        return Err(crate::errors::input_err(
            "run_rt_tddft: dt must be positive and n_steps at least 1",
        ));
    }
    if mol.inner.multiplicity != 1 {
        return Err(crate::errors::input_err(
            "run_rt_tddft: closed-shell only (multiplicity 1)",
        ));
    }
    if let Some(name) = functional {
        ferric_rt::check_functional(name).map_err(input)?;
    } else if k.sets_a_grid() {
        return Err(crate::errors::input_err(
            "run_rt_tddft: the grid_* settings set the Kohn-Sham grid, and functional=None \
             (Hartree-Fock) builds none",
        ));
    }
    if let Some(cubes) = &k.cubes {
        cubes.check(&mol.inner).map_err(input)?;
    }
    let mut cfg = RhfConfig::default().with_external_potential(
        build_external_potential_with_smeared(k.point_charges, None, None),
    );
    cfg.set_correlated_density_conv();
    ScfConv::new(k.scf_max_iter, k.scf_energy_conv, k.scf_density_conv).apply(&mut cfg);
    let sys = prepare(py, mol, basis_set)?;
    let scf = if let Some(name) = functional {
        cfg =
            crate::mp2::ks_reference_config(cfg, name, None, &crate::DfAuxKwargs::new(None, None))?;
        cfg.dft_grid = resolve_dft_grid_with_cut(
            Some(name),
            k.grid_radial,
            k.grid_angular,
            k.grid_prune.as_deref(),
            k.grid_weight_cut,
            k.grid_partition.as_deref(),
        )?;
        let plan = crate::scf::reference_plan_for("run_rt_tddft", None, &cfg, sys.mol(), false)?;
        solve_ks_ladder_reference(None, &sys, &cfg, &plan)?.0
    } else {
        let plan = crate::scf::reference_plan_for("run_rt_tddft", None, &cfg, sys.mol(), false)?;
        solve_rhf_reference(None, "run_rt_tddft", &sys, &cfg, &plan)?.0
    };
    let scf = scf.into_converged().map_err(make_err)?;
    // Only Rust values are borrowed, so the GIL is released for the run.
    let r = py
        .detach(|| {
            let ctx = ParallelContext::default();
            let (mol, prep, bounds) = (sys.mol(), sys.basis(), sys.bounds());
            match &k.cubes {
                Some(cubes) => run_rt_with_cubes(
                    &RtSystem {
                        ctx: &ctx,
                        mol,
                        prep,
                        bounds,
                        config: &cfg,
                        scf: &scf,
                    },
                    &rt,
                    cubes,
                    &basis_set.inner,
                ),
                None => run_rt(&ctx, mol, prep, bounds, &cfg, &scf, &rt),
            }
        })
        .map_err(make_err)?;
    let reference = reference_certificate(sys.mol(), &scf, &cfg, &basis_set.inner);
    let certificate_data =
        rt_certificate(&reference, &rt).with_build(ferric_core::certificate::BuildStamp::new(
            ferric_build_info::VERSION,
            ferric_build_info::COMMIT,
            ferric_build_info::DIRTY,
        ));
    Ok(PyRtResult {
        scf_energy: scf.energy,
        rt: r,
        certificate_data,
    })
}
