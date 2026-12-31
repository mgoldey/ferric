//! Full-rank RPA under its own names: `run_rpa`, `run_u_rpa` and the shorthands
//! `run_laplace_rpa`, `run_imaginary_time_rpa` and `run_plasmon_rpa`. Nothing here computes or
//! truncates dielectric eigenmodes; that is `run_pdep_rpa`.

use super::*;
use crate::frozen_core::FrozenCoreArg;
use crate::reference_file::{solve_rhf_reference, with_read_route, ReferenceFile};
use crate::rpa::{pdep_rpa_total_gradient, refuse_pdep_rpa_gradient, GradientScope};
use ferric_core::certificate::Certificate;
use ferric_rpa::imaginary_time::{imaginary_time_preflight, imaginary_time_rpa_on, ImaginaryTime};
use ferric_rpa::rpa_route::RpaRoute as Route;
use ferric_scf::result::ScfResult;
use ferric_scf::PreparedAux;
use pyo3::types::PyDict;

/// Add this file's class and functions to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRpaResult>()?;
    m.add_function(wrap_pyfunction!(run_rpa, m)?)?;
    m.add_function(wrap_pyfunction!(run_u_rpa, m)?)?;
    m.add_function(wrap_pyfunction!(run_laplace_rpa, m)?)?;
    m.add_function(wrap_pyfunction!(run_imaginary_time_rpa, m)?)?;
    m.add_function(wrap_pyfunction!(run_plasmon_rpa, m)?)?;
    Ok(())
}

/// `route=`, checked before the SCF.
fn parse_route(who: &str, raw: Option<&str>) -> PyResult<Route> {
    raw.map_or(Ok(Route::default()), Route::parse)
        .map_err(|e| crate::errors::input_err(format!("{who}: {e}")))
}

/// `local_fit=` and `propagator=`: read by the imaginary-time route only.
fn parse_windows(
    who: &str,
    route: Route,
    local_fit: Option<(f64, f64)>,
    propagator: Option<(f64, f64)>,
) -> PyResult<ImaginaryTime> {
    let windows = ImaginaryTime {
        local_fit,
        propagator,
    };
    if route != Route::ImaginaryTime && windows != ImaginaryTime::default() {
        return Err(crate::errors::input_err(format!(
            "{who}: local_fit and propagator are windows of route=\"imaginary-time\"; \
             route={:?} does not read them",
            route.label()
        )));
    }
    windows
        .validate()
        .map_err(|e| crate::errors::input_err(format!("{who}: {e}")))?;
    Ok(windows)
}

/// The frequency-grid keywords.
struct Grid<'a> {
    n_quad: Option<usize>,
    quadrature: Option<&'a str>,
    u0: Option<f64>,
}

impl Grid<'_> {
    fn config(
        &self,
        who: &str,
        route: Route,
        frozen_core: usize,
        memory_budget_gb: Option<f64>,
    ) -> PyResult<ferric_rpa::PdepRpaConfig> {
        let given = self.n_quad.is_some() || self.quadrature.is_some() || self.u0.is_some();
        if route == Route::Plasmon && given {
            return Err(crate::errors::input_err(format!(
                "{who}: route=\"plasmon\" has no frequency grid; omit n_quad, quadrature and u0"
            )));
        }
        if self.n_quad == Some(0) {
            return Err(crate::errors::input_err(format!(
                "{who}: n_quad must be at least 1 (got 0)"
            )));
        }
        let cfg = crate::gw::PdepArgs {
            frozen_core,
            n_quad: self.n_quad,
            quadrature: self.quadrature,
            u0: self.u0,
            memory_budget_gb,
            ..Default::default()
        }
        .for_rpa()?;
        Ok(ferric_rpa::PdepRpaConfig {
            need_eigenvalues_freq: false,
            chi0_backend: route.chi0_backend(),
            ..cfg
        })
    }
}

/// Full-rank direct RPA on a Hartree-Fock reference (`run_rpa`, `run_u_rpa`).
#[pyclass(frozen)]
#[pyo3(name = "RpaResult")]
pub(crate) struct PyRpaResult {
    /// Energy of the reference: RHF, or the UHF / ROHF one of `run_u_rpa`.
    #[pyo3(get)]
    rhf_energy: f64,
    /// RPA correlation energy, without `e_singles`.
    #[pyo3(get)]
    e_rpa: f64,
    /// Second-order singles energy of a ROHF reference, in `total_energy`;
    /// None for RHF and UHF.
    #[pyo3(get)]
    e_singles: Option<f64>,
    #[pyo3(get)]
    total_energy: f64,
    /// "log-det", "laplace:N", "imaginary-time" or "plasmon".
    #[pyo3(get)]
    route: String,
    quad_freqs: Vec<f64>,
    quad_weights: Vec<f64>,
    gradient_data: Option<Array2<f64>>,
    certificate_data: Certificate,
}

stored_method_result!(PyRpaResult, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyRpaResult {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Imaginary frequencies of the integral, Hartree; empty for "plasmon".
    #[getter]
    fn quad_freqs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.quad_freqs)
    }
    /// Weights of `quad_freqs`.
    #[getter]
    fn quad_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.quad_weights)
    }
    /// Analytic nuclear gradient of `total_energy`, (natoms, 3) in
    /// Hartree/Bohr; None unless run with `with_gradient=True`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.gradient_data
            .as_ref()
            .map(|g| PyArray2::from_array(py, g))
    }
    fn __repr__(&self) -> String {
        format!(
            "RpaResult(total_energy={:.10}, e_rpa={:.10}, route={:?})",
            self.total_energy, self.e_rpa, self.route
        )
    }
}

/// What the correlation step reads besides the reference.
struct Job<'a> {
    who: &'static str,
    route: Route,
    windows: ImaginaryTime,
    cfg: ferric_rpa::PdepRpaConfig,
    aux_name: &'a str,
}

impl Job<'_> {
    /// The memory check of the routes that hold more than the log-det, before the reference SCF.
    fn preflight(&self, dfbs: &PreparedAux<'_>, unrestricted: bool) -> PyResult<()> {
        if !matches!(self.route, Route::Plasmon | Route::ImaginaryTime) {
            return Ok(());
        }
        let sys = dfbs.system();
        let nmo = ferric_scf::lindep::retained_orbitals(sys.basis()).map_err(make_err)?;
        let sizes = (nmo, dfbs.basis().nbasis());
        let (mol, core) = (sys.mol(), self.cfg.frozen_core);
        let check = |budget| match self.route {
            Route::Plasmon => {
                ferric_rpa::plasmon::plasmon_preflight(mol, unrestricted, sizes, core, budget)
            }
            _ => imaginary_time_preflight(mol, sizes, core, &self.windows, budget),
        };
        // Without a limit, only a bad frozen core is left to report.
        check(Some(usize::MAX)).map_err(make_err)?;
        check(self.cfg.memory_budget_bytes).map_err(|e| {
            pyo3::exceptions::PyMemoryError::new_err(format!(
                "{e}\n{}: route=\"log-det\" gives the same energy in less memory",
                self.who
            ))
        })
    }

    fn run(
        &self,
        py: Python<'_>,
        dfbs: &PreparedAux<'_>,
        scf: &ScfResult,
        reference: &Certificate,
    ) -> PyResult<PyRpaResult> {
        let cfg = &self.cfg;
        let out = |e_rpa: f64, e_singles: Option<f64>, certificate_data| PyRpaResult {
            rhf_energy: scf.energy,
            e_rpa,
            e_singles,
            total_energy: scf.energy + e_rpa + e_singles.unwrap_or(0.0),
            route: self.route.label(),
            quad_freqs: Vec::new(),
            quad_weights: Vec::new(),
            gradient_data: None,
            certificate_data,
        };
        if self.route == Route::Plasmon {
            let budget = cfg.memory_budget_bytes;
            let r = py
                .detach(|| ferric_rpa::plasmon::plasmon_rpa_on(dfbs, scf, cfg.frozen_core, budget))
                .map_err(make_err)?;
            let c = ferric_rpa::certificate::plasmon_certificate(
                reference,
                self.aux_name,
                cfg.frozen_core,
            );
            return Ok(out(r.e_rpa, r.e_singles, c));
        }
        if self.route == Route::ImaginaryTime {
            let r = py
                .detach(|| imaginary_time_rpa_on(dfbs, scf, cfg, &self.windows))
                .map_err(make_err)?;
            let c = ferric_rpa::certificate::imaginary_time_certificate(
                reference,
                self.aux_name,
                cfg,
                &self.windows,
                &r,
            );
            return Ok(PyRpaResult {
                quad_freqs: r.grid.freqs,
                quad_weights: r.grid.weights,
                ..out(r.e_rpa, None, c)
            });
        }
        let r = py
            .detach(|| match scf.spin {
                ferric_scf::Spin::Restricted => ferric_rpa::run_pdep_rpa_energy_on(dfbs, scf, cfg),
                _ => {
                    let fit = ferric_mo::omega_ri::RiFit::Coulomb;
                    ferric_rpa::run_u_pdep_rpa_energy_on(dfbs, scf, cfg, &fit)
                }
            })
            .map_err(make_err)?;
        let c = ferric_rpa::certificate::full_rpa_certificate(reference, self.aux_name, cfg, &r);
        Ok(PyRpaResult {
            quad_freqs: r.quad_freqs,
            quad_weights: r.quad_weights,
            ..out(r.e_rpa, r.e_singles, c)
        })
    }
}

/// Direct RPA (dRPA) correlation energy on a closed-shell RHF reference, with
/// nothing truncated: the RI approximation and the frequency grid are the only
/// ones. Total energy = E_RHF + E_c^RPA.
///
/// `route` picks how the one energy is computed:
/// - "log-det" (default): the imaginary-frequency integral of
///   `ln det(1 + Pi) - tr Pi` in the auxiliary basis.
/// - "laplace" (7 points) or "laplace:N" (N = 3, 5, 7): the same integral with
///   the energy denominator as a sum of exponentials in imaginary time. It is
///   used at the low frequencies its points cover and the exact denominator
///   above them. Same cost as "log-det".
/// - "imaginary-time": the same integral with the whole response function summed
///   over 12 to 30 imaginary times. `local_fit=(inner, outer)` fits each localized
///   occupied orbital on the auxiliary shells near it: whole within `inner`
///   Angstrom of its centre, absent beyond `outer`. `propagator=(inner, outer)`
///   does the same for the pairs of occupied orbitals and needs `local_fit`. Both
///   are approximations, off unless given; (6, 9) with (8, 10) changed octane /
///   def2-SVP by 2.2e-6 Hartree.
/// - "plasmon": half the sum of the RPA excitation energies minus their
///   uncoupled values, from one dense eigenvalue problem over all
///   (occupied, virtual) pairs. No frequency grid; for small molecules (memory
///   grows as N^4, time as N^6). A run over the memory budget raises
///   MemoryError before the SCF.
///
/// `n_quad` / `quadrature` / `u0` set the frequency grid as in `run_pdep_rpa`
/// (default: the 20-point elliptic rule) and raise with "plasmon". The
/// reference keywords are those of `run_pdep_rpa`. `with_gradient=True` adds
/// the analytic nuclear gradient (`result.gradient()`), route "log-det" only.
///
/// `run_pdep_rpa` computes the dielectric eigenmodes as well, and can truncate
/// them; `run_drpa` solves the same energy by the ring amplitude equations.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None, *, route=None, local_fit=None, propagator=None,
    frozen_core=None, n_quad=None, quadrature=None, u0=None,
    k_builder=None, df_j_aux=None, df_k_aux=None, memory_budget_gb=None,
    point_charges=None, external_field=None, solvent=None, pcm_lebedev_order=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None,
    scf_df_guess=None, scf_ri_k_local=None, with_gradient=false,
    save_reference=None, read_reference=None, reference_file=None,
    read_reference_other_build=false,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rpa(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    route: Option<&str>,
    local_fit: Option<(f64, f64)>,
    propagator: Option<(f64, f64)>,
    frozen_core: Option<FrozenCoreArg>,
    n_quad: Option<usize>,
    quadrature: Option<&str>,
    u0: Option<f64>,
    k_builder: Option<&str>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    memory_budget_gb: Option<f64>,
    point_charges: Option<Vec<(f64, f64, f64, f64)>>,
    external_field: Option<(f64, f64, f64)>,
    solvent: Option<&Bound<'_, PyAny>>,
    pcm_lebedev_order: Option<usize>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    scf_ri_k_local: Option<f64>,
    with_gradient: bool,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
) -> PyResult<PyRpaResult> {
    const WHO: &str = "run_rpa";
    // Every keyword is checked before the SCF.
    let route = parse_route(WHO, route)?;
    let windows = parse_windows(WHO, route, local_fit, propagator)?;
    if mol.inner.multiplicity != 1 {
        return Err(crate::errors::input_err(format!(
            "{WHO}: closed shell only (multiplicity {}); use run_u_rpa",
            mol.inner.multiplicity
        )));
    }
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set(WHO, auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    let fc = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let file = ReferenceFile::new(
        WHO,
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
    let grid = Grid {
        n_quad,
        quadrature,
        u0,
    };
    let job = Job {
        who: WHO,
        route,
        windows,
        cfg: grid.config(WHO, route, fc.unwrap_or(0), memory_budget_gb)?,
        aux_name: &auxbasis.inner.name,
    };
    if with_gradient {
        if route != Route::LogDet {
            return Err(crate::errors::input_err(format!(
                "{WHO}: with_gradient=True differentiates route=\"log-det\" only"
            )));
        }
        refuse_pdep_rpa_gradient(&GradientScope {
            who: WHO,
            multiplicity: 1,
            trunc_thresh: None,
            chi0_sparsity: None,
            chi0_backend: None,
            k_builder,
            df_aux: df_aux.any(),
            environment: point_charges.is_some() || external_field.is_some() || solvent.is_some(),
            properties: false,
            run_diagnostics: false,
        })?;
    }
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    job.preflight(&dfbs, false)?;
    let pcm = build_pcm_config(solvent, pcm_lebedev_order)?;
    let mut scf_config = rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    if with_gradient && scf_density_conv.is_none() {
        // The analytic gradient's reference setting, as in `run_pdep_rpa`.
        scf_config.set_density_conv(1e-9);
    }
    let mut scf_config = df_aux.apply(scf_config)?;
    scf_config.external_potential = build_external_potential(point_charges, external_field);
    scf_config.pcm = pcm;
    let df_guess = crate::scf::reference_plan(WHO, scf_df_guess, &scf_config, sys.mol())?;
    let (rhf, read_from) = solve_rhf_reference(file.as_ref(), WHO, &sys, &scf_config, &df_guess)?;
    let reference = with_read_route(
        reference_certificate(sys.mol(), &rhf, &scf_config, &basis_set.inner),
        read_from,
    );
    let mut r = job.run(py, &dfbs, &rhf, &reference)?;
    r.certificate_data = ferric_core::certificate::with_anchor_envelope(
        r.certificate_data,
        "PDEP-RPA",
        sys.mol(),
        &basis_set.inner,
        Some(&auxbasis.inner),
    );
    if with_gradient {
        let g = py.detach(|| pdep_rpa_total_gradient(&dfbs, &rhf, &job.cfg));
        r.gradient_data = Some(g.map_err(make_err)?);
    }
    Ok(r)
}

/// `run_rpa` for an open shell: direct RPA from the spin-summed response
/// `Pi_alpha + Pi_beta` on a UHF reference (default) or a ROHF one
/// (`reference="rohf"`, whose second-order singles are `e_singles` and part of
/// `total_energy`). `route`, the grid and the reference keywords are
/// `run_rpa`'s; `scf_mom_after_iter` is `run_uhf`'s `mom_after_iter`. No
/// gradient. For the dielectric eigenmodes, their truncation, or a starting
/// density, use `run_u_pdep_rpa`.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None, *, route=None, reference=None,
    frozen_core=None, n_quad=None, quadrature=None, u0=None,
    k_builder=None, df_j_aux=None, df_k_aux=None, memory_budget_gb=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None,
    scf_ri_k_local=None, scf_mom_after_iter=None,
    save_reference=None, read_reference=None, reference_file=None,
    read_reference_other_build=false,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_u_rpa(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    route: Option<&str>,
    reference: Option<&str>,
    frozen_core: Option<FrozenCoreArg>,
    n_quad: Option<usize>,
    quadrature: Option<&str>,
    u0: Option<f64>,
    k_builder: Option<&str>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_ri_k_local: Option<f64>,
    scf_mom_after_iter: Option<usize>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
) -> PyResult<PyRpaResult> {
    const WHO: &str = "run_u_rpa";
    // Every keyword is checked before the SCF.
    let route = parse_route(WHO, route)?;
    if route == Route::ImaginaryTime {
        return Err(crate::errors::input_err(format!(
            "{WHO}: route=\"imaginary-time\" is closed shell only (run_rpa)"
        )));
    }
    let spin = crate::gw::parse_open_shell_reference(reference, "run_rpa")?;
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set(WHO, auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    let fc = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let file = ReferenceFile::new(
        WHO,
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
    let grid = Grid {
        n_quad,
        quadrature,
        u0,
    };
    let job = Job {
        who: WHO,
        route,
        windows: ImaginaryTime::default(),
        cfg: grid.config(WHO, route, fc.unwrap_or(0), memory_budget_gb)?,
        aux_name: &auxbasis.inner.name,
    };
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    job.preflight(&dfbs, true)?;
    let mut scf_config = df_aux.apply(rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?)?;
    scf_config.mom_after_iter = scf_mom_after_iter.unwrap_or(0);
    let (scf, read_from) =
        crate::reference_file::solve_open_shell_reference(file.as_ref(), &sys, &scf_config, spin)?;
    let reference = with_read_route(
        reference_certificate(sys.mol(), &scf, &scf_config, &basis_set.inner),
        read_from,
    );
    job.run(py, &dfbs, &scf, &reference)
}

/// Call `run_rpa` with `route` fixed and every other keyword forwarded.
fn with_route(
    py: Python<'_>,
    who: &str,
    route: &str,
    args: (
        &Bound<'_, PyAny>,
        &Bound<'_, PyAny>,
        Option<&Bound<'_, PyAny>>,
    ),
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let kwargs = match kwargs {
        Some(k) => k.copy()?,
        None => PyDict::new(py),
    };
    if kwargs.contains("route")? {
        return Err(crate::errors::input_err(format!(
            "{who} is run_rpa(route={route:?}); omit route here or call run_rpa"
        )));
    }
    kwargs.set_item("route", route)?;
    let f = wrap_pyfunction!(run_rpa, py)?;
    Ok(f.call(args, Some(&kwargs))?.unbind())
}

/// `run_rpa(route="laplace:N")`, `N = n_laplace` (3, 5 or 7; default 7): the
/// RPA energy with the energy denominator as a sum of exponentials in
/// imaginary time. Dense matrices, nothing local or truncated. Every other
/// keyword of `run_rpa` is accepted.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, *, n_laplace=7, **kwargs))]
pub(crate) fn run_laplace_rpa(
    py: Python<'_>,
    mol: &Bound<'_, PyAny>,
    basis_set: &Bound<'_, PyAny>,
    auxbasis: Option<&Bound<'_, PyAny>>,
    n_laplace: usize,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let route = format!("laplace:{n_laplace}");
    let args = (mol, basis_set, auxbasis);
    with_route(py, "run_laplace_rpa", &route, args, kwargs)
}

/// `run_rpa(route="imaginary-time")`: the RPA energy with the response function
/// summed over imaginary times. `local_fit` and `propagator`, windows in Angstrom,
/// make it local; without them nothing is left out. Every other keyword of
/// `run_rpa` is accepted.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, **kwargs))]
pub(crate) fn run_imaginary_time_rpa(
    py: Python<'_>,
    mol: &Bound<'_, PyAny>,
    basis_set: &Bound<'_, PyAny>,
    auxbasis: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let args = (mol, basis_set, auxbasis);
    with_route(py, "run_imaginary_time_rpa", "imaginary-time", args, kwargs)
}

/// `run_rpa(route="plasmon")`: the RPA energy from the RPA excitation energies,
/// with no frequency grid. For small molecules. Every other keyword of
/// `run_rpa` is accepted, except the grid's.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, **kwargs))]
pub(crate) fn run_plasmon_rpa(
    py: Python<'_>,
    mol: &Bound<'_, PyAny>,
    basis_set: &Bound<'_, PyAny>,
    auxbasis: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let args = (mol, basis_set, auxbasis);
    with_route(py, "run_plasmon_rpa", "plasmon", args, kwargs)
}
