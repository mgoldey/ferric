//! `ferric.run_casci`: CAS-CI (`ferric_ci::run_cas_ci`) with spin-summed
//! 1- and 2-RDMs, and `ferric.run_casscf`: two-step CASSCF
//! (`ferric_ci::run_casscf`), both on a closed-shell exact-J/K RHF reference,
//! and `ferric.run_nevpt2`: SC-NEVPT2 (`ferric_ci::sc_nevpt2`) on either.
//! `run_casscf` and `run_nevpt2` run `ferric_ci::driver`, as the CLI kinds
//! `casscf` and `nevpt2` do, and carry those kinds' certificates.

use crate::{budget_bytes_from_gb, make_err, prepare, PyBasisSet, PyMolecule};
use ferric_ci::driver::{rhf_start, ScfStart};
use ferric_core::certificate::{BuildStamp, Certificate};
use ndarray::{Array2, Array4};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray4, PyReadonlyArray2};
use pyo3::prelude::*;

/// Library capability name on the certificate (no CLI `method.kind`).
const CAPABILITY: &str = "casci";

/// `(orbitals, energies)`.
type OrbitalsAndEnergies<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

/// The build this extension was compiled from.
fn build_stamp() -> BuildStamp {
    BuildStamp::new(
        ferric_build_info::VERSION,
        ferric_build_info::COMMIT,
        ferric_build_info::DIRTY,
    )
}

#[pyclass(frozen)]
#[pyo3(name = "CasCiResult")]
struct PyCasCiResult {
    #[pyo3(get)]
    e_total: f64,
    #[pyo3(get)]
    e_core: f64,
    #[pyo3(get)]
    e_active: f64,
    #[pyo3(get)]
    rhf_energy: f64,
    #[pyo3(get)]
    n_determinants: usize,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    active_start: usize,
    n_alpha_str: usize,
    n_beta_str: usize,
    ci: Vec<f64>,
    dm1: Option<Array2<f64>>,
    dm2: Option<Array4<f64>>,
    h_active: Array2<f64>,
    eri_active: Array4<f64>,
    mo_coeff_active: Array2<f64>,
    certificate_data: Certificate,
}

stored_method_result!(PyCasCiResult, total_energy: e_total, certificate: certificate_data);

#[pymethods]
impl PyCasCiResult {
    /// Validation certificate (schema of `RhfResult.certificate`).
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// CI coefficients, shape `(n_alpha_strings, n_beta_strings)`; strings in
    /// ascending bitmask order (bit `p` = active orbital `p` occupied).
    #[getter]
    fn ci_vector<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let a = Array2::from_shape_vec((self.n_alpha_str, self.n_beta_str), self.ci.clone())
            .map_err(make_err)?;
        Ok(a.into_pyarray(py))
    }
    /// `dm1[p,q] = <E_pq>` over the active orbitals, or `None` when
    /// `compute_rdms=False`.
    #[getter]
    fn dm1<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.dm1.clone().map(|a| a.into_pyarray(py))
    }
    /// `dm2[p,q,r,s] = Σ_στ <a†_{pσ} a†_{rτ} a_{sτ} a_{qσ}>` (PySCF
    /// `make_rdm12` convention), or `None`.
    #[getter]
    fn dm2<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray4<f64>>> {
        self.dm2.clone().map(|a| a.into_pyarray(py))
    }
    /// Active one-electron integrals including the inactive-core potential.
    #[getter]
    fn h_active<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.h_active.clone().into_pyarray(py)
    }
    /// Active two-electron integrals `(pq|rs)`, chemist notation.
    #[getter]
    fn eri_active<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f64>> {
        self.eri_active.clone().into_pyarray(py)
    }
    /// Active RHF orbitals, shape `(nbasis, n_active)`.
    #[getter]
    fn mo_coeff_active<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.mo_coeff_active.clone().into_pyarray(py)
    }
    fn __repr__(&self) -> String {
        format!(
            "CasCiResult(e_total={:.10}, n_determinants={}, converged={})",
            self.e_total, self.n_determinants, self.converged
        )
    }
}

/// CAS-CI on the canonical RHF orbitals ``active_start ..
///     active_start + n_active`` (exact-J/K RHF; closed-shell reference),
///     lowest root of the ``(n_alpha, n_beta)`` sector. ``active_start``
///     defaults to ``(N - n_alpha - n_beta) / 2``.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, n_active, n_elec_active, active_start=None, compute_rdms=true, conv_thresh=1e-9, max_subspace=50, max_iter=200, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None))]
#[allow(clippy::too_many_arguments)]
fn run_casci(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    n_active: usize,
    n_elec_active: (usize, usize),
    active_start: Option<usize>,
    compute_rdms: bool,
    conv_thresh: f64,
    max_subspace: usize,
    max_iter: usize,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
) -> PyResult<PyCasCiResult> {
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let mol = sys.mol();
    let nelec = mol.nelec() as usize;
    let n_act_el = n_elec_active.0 + n_elec_active.1;
    let active_start = match active_start {
        Some(s) => s,
        None => {
            if n_act_el > nelec || !(nelec - n_act_el).is_multiple_of(2) {
                return Err(make_err(format!(
                    "run_casci: {n_act_el} active electrons do not leave an even inactive \
                     count out of {nelec}"
                )));
            }
            (nelec - n_act_el) / 2
        }
    };
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let start = ScfStart {
        max_iter: scf_max_iter,
        energy_conv: scf_energy_conv,
        density_conv: scf_density_conv,
        gc_rotation: None,
        jk_digest: None,
        gc_kernel: None,
    };
    let rhf = py
        .detach(|| rhf_start(&sys, start, budget))
        .map_err(make_err)?;
    let cfg = ferric_ci::CasCiConfig {
        n_active,
        n_elec_active,
        active_start,
        conv_thresh,
        max_subspace,
        max_iter,
        memory_budget_bytes: budget,
        held_bytes: 0,
        compute_rdms,
    };
    let r = py
        .detach(|| ferric_ci::driver::casci_on(&sys, &rhf, &cfg))
        .map_err(make_err)?;

    let mut cert = Certificate::ungraded(CAPABILITY).with_build(build_stamp());
    if !r.converged {
        cert.push_warning(format!(
            "CAS-CI Davidson did not reach conv_thresh {conv_thresh:e} in {} iterations",
            r.iterations
        ));
    }
    let n = n_active;
    let mos = rhf.mos_r();
    let mo_coeff_active = mos
        .slice(ndarray::s![.., active_start..active_start + n])
        .to_owned();
    let eri_active =
        Array4::from_shape_vec((n, n, n, n), r.integrals.eri.clone()).map_err(make_err)?;
    let (dm1, dm2) = match r.rdms {
        Some(d) => (Some(d.dm1), Some(d.dm2)),
        None => (None, None),
    };
    Ok(PyCasCiResult {
        e_total: r.e_total,
        e_core: r.e_core,
        e_active: r.e_active,
        rhf_energy: rhf.energy,
        n_determinants: r.n_determinants,
        converged: r.converged,
        iterations: r.iterations,
        active_start,
        n_alpha_str: ferric_ci::strings::enumerate_strings(n, n_elec_active.0).len(),
        n_beta_str: ferric_ci::strings::enumerate_strings(n, n_elec_active.1).len(),
        ci: r.ci_vector,
        dm1,
        dm2,
        h_active: r.integrals.h.clone(),
        eri_active,
        mo_coeff_active,
        certificate_data: cert,
    })
}

#[pyclass(frozen)]
#[pyo3(name = "CasScfResult")]
struct PyCasScfResult {
    #[pyo3(get)]
    e_total: f64,
    #[pyo3(get)]
    e_core: f64,
    #[pyo3(get)]
    rhf_energy: f64,
    #[pyo3(get)]
    n_determinants: usize,
    #[pyo3(get)]
    iterations: usize,
    #[pyo3(get)]
    grad_norm: f64,
    #[pyo3(get)]
    converged: bool,
    #[pyo3(get)]
    ci_residual_norm: f64,
    /// Times the CI state changed during the optimization: at an orbital step,
    /// or because the check at the converged orbitals found a lower root.
    #[pyo3(get)]
    root_changes: usize,
    #[pyo3(get)]
    n_core: usize,
    /// Integral route the run used: "dense", "direct" or "ri".
    #[pyo3(get)]
    integrals: String,
    /// Auxiliary basis of the RI route, `None` on the exact routes.
    #[pyo3(get)]
    auxbasis: Option<String>,
    /// Lowest eigenvalue of the CI-relaxed orbital Hessian at `mo_coeff`
    /// (Ha); `None` with `casscf_stability="off"` or an unconverged run.
    #[pyo3(get)]
    stability_lowest_eigenvalue: Option<f64>,
    /// Verdict of that check: "STABLE", "UNSTABLE" (a saddle), "MARGINAL"
    /// or "INDETERMINATE ..." (also when the eigenvalue found is not negative
    /// but was not confirmed as the lowest); `None` without a check.
    #[pyo3(get)]
    stability_verdict: Option<String>,
    /// Steps taken along negative modes (`casscf_stability="follow"`).
    #[pyo3(get)]
    stability_follow_steps: usize,
    n_alpha_str: usize,
    n_beta_str: usize,
    ci: Vec<f64>,
    dm1: Array2<f64>,
    dm2: Array4<f64>,
    mo_coeff: Array2<f64>,
    mo_energy: Option<Vec<f64>>,
    certificate_data: Certificate,
}

stored_method_result!(PyCasScfResult, total_energy: e_total, certificate: certificate_data);

#[pymethods]
impl PyCasScfResult {
    /// Validation certificate (schema of `RhfResult.certificate`).
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// CI coefficients, shape `(n_alpha_strings, n_beta_strings)`, in the
    /// optimized active orbitals.
    #[getter]
    fn ci_vector<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let a = Array2::from_shape_vec((self.n_alpha_str, self.n_beta_str), self.ci.clone())
            .map_err(make_err)?;
        Ok(a.into_pyarray(py))
    }
    /// Spin-summed 1-RDM over the active orbitals.
    #[getter]
    fn dm1<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.dm1.clone().into_pyarray(py)
    }
    /// Spin-summed 2-RDM (PySCF `make_rdm12` convention).
    #[getter]
    fn dm2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray4<f64>> {
        self.dm2.clone().into_pyarray(py)
    }
    /// Optimized orbitals, shape `(nbasis, nmo)`: core, active, virtual.
    /// Canonical when `run_casscf(canonicalize=True)`.
    #[getter]
    fn mo_coeff<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.mo_coeff.clone().into_pyarray(py)
    }
    /// Diagonal of `F^I + F^A` in `mo_coeff` (Ha) when canonicalized, else
    /// `None`.
    #[getter]
    fn mo_energy<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray1<f64>>> {
        self.mo_energy.clone().map(|v| v.into_pyarray(py))
    }
    fn __repr__(&self) -> String {
        format!(
            "CasScfResult(e_total={:.10}, iterations={}, grad_norm={:.1e}, converged={})",
            self.e_total, self.iterations, self.grad_norm, self.converged
        )
    }
}

/// Two-step CASSCF from the canonical exact-J/K RHF orbitals:
///     ``n_active`` active orbitals above ``n_core`` doubly occupied ones,
///     lowest root of the ``(n_alpha, n_beta)`` sector (one restricted orbital
///     set; ``n_alpha != n_beta`` gives the lowest state of that ``M_s``). The
///     molecule must have an even electron count for the RHF start. Each macro
///     iteration solves the CAS-CI with RDMs and takes an orbital step:
///     ``casscf_optimizer="ah"`` (default) is an augmented-Hessian step on the
///     exact orbital Hessian at fixed RDMs, ``"bfgs"`` inverse BFGS from an
///     approximate diagonal Hessian (1.4 to 5 times the macro iterations, no
///     Hessian products). Converged when
///     ``grad_norm < casscf_grad_tol`` and the energy change is below
///     ``casscf_energy_tol``; otherwise a ``RuntimeWarning`` is emitted and
///     ``converged`` is False. ``n_core`` defaults to
///     ``(N - n_alpha - n_beta) / 2``. ``canonicalize=True`` returns canonical
///     orbitals (see ``CasScfResult.mo_coeff``) with the CI vector and RDMs in
///     them, and fills ``mo_energy``. ``casscf_integrals="direct"``
///     rebuilds J/K and ``(pu|vw)`` from shell quartets every iteration with
///     Schwarz threshold ``casscf_integral_thresh`` (default 1e-12), with no
///     ``nbas^4`` array; ``"dense"`` holds the ``nbas^4`` AO block; ``"auto"``
///     (default) is dense when that block fits in half the memory budget, else
///     direct with a threshold of 1e-13, the same energy to rounding;
///     ``"ri"`` density-fits the integrals in the bundled auxiliary basis
///     ``casscf_auxbasis`` (required there and refused elsewhere, e.g.
///     ``"def2-universal-jkfit"``), holding ``naux * nbas^2`` doubles. RI is an
///     approximation of the Hamiltonian: the energy differs from the exact one
///     by the fitting error, and the certificate records it (``ri``) and is
///     capped to Proven (narrow). ``casscf_stability="follow"`` (the
///     default) computes the lowest eigenvalue of the CI-relaxed orbital Hessian
///     at the converged point (Davidson, one CI linear solve per product; 0.5 to 3
///     times the CASSCF itself); at a saddle (a negative eigenvalue) the orbitals
///     step along the negative mode and converge again, and a point still
///     unstable after 5 steps is returned with ``converged=False``.
///     ``"check"`` computes the eigenvalue only: a saddle is returned, emits a
///     ``RuntimeWarning`` and caps the certificate to ``"ungraded"``. ``"off"``
///     skips the check, so the result may be a saddle.
///     ``casscf_stability_max_iter`` (default 100) and
///     ``casscf_stability_max_subspace`` (default 40, at least 4) limit that
///     check's eigensolve. One that reaches them without confirming its lowest
///     eigenvalue goes on once with twice the iterations and, if the memory
///     budget holds it, twice the subspace; only then is the check
///     INDETERMINATE. ``ValueError`` with ``casscf_stability="off"``.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, n_active, n_elec_active, n_core=None, casscf_grad_tol=1e-7, casscf_energy_tol=1e-12, casscf_max_iter=300, casscf_max_step=0.2, ci_conv_thresh=1e-10, ci_max_subspace=50, ci_max_iter=200, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, canonicalize=false, casscf_integrals="auto", casscf_integral_thresh=None, casscf_optimizer="ah", casscf_auxbasis=None, casscf_stability="follow", casscf_stability_max_iter=None, casscf_stability_max_subspace=None))]
#[allow(clippy::too_many_arguments)]
fn run_casscf(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    n_active: usize,
    n_elec_active: (usize, usize),
    n_core: Option<usize>,
    casscf_grad_tol: f64,
    casscf_energy_tol: f64,
    casscf_max_iter: usize,
    casscf_max_step: f64,
    ci_conv_thresh: f64,
    ci_max_subspace: usize,
    ci_max_iter: usize,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    canonicalize: bool,
    casscf_integrals: &str,
    casscf_integral_thresh: Option<f64>,
    casscf_optimizer: &str,
    casscf_auxbasis: Option<&str>,
    casscf_stability: &str,
    casscf_stability_max_iter: Option<usize>,
    casscf_stability_max_subspace: Option<usize>,
) -> PyResult<PyCasScfResult> {
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let integrals = ferric_ci::casscf::CasScfIntegrals::parse_config_str(
        casscf_integrals,
        casscf_integral_thresh,
        casscf_auxbasis,
    )
    .map_err(|e| make_err(format!("run_casscf: casscf_{e}")))?;
    let optimizer = ferric_ci::CasScfOptimizer::parse_config_str(casscf_optimizer)
        .map_err(|e| make_err(format!("run_casscf: casscf_{e}")))?;
    let stability = ferric_ci::CasScfStabilityMode::parse_config_str(casscf_stability)
        .map_err(|e| make_err(format!("run_casscf: casscf_{e}")))?;
    let stability_limits = crate::scf::stability_limits(
        "casscf_",
        stability != ferric_ci::CasScfStabilityMode::Off,
        casscf_stability_max_iter,
        casscf_stability_max_subspace,
    )?;
    let sys = prepare(py, mol, basis_set)?;
    let mol = sys.mol();
    let n_core = match n_core {
        Some(s) => s,
        None => {
            ferric_ci::driver::default_n_core(mol.nelec() as usize, n_elec_active, "run_casscf")
                .map_err(make_err)?
        }
    };
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let start = ScfStart {
        max_iter: scf_max_iter,
        energy_conv: scf_energy_conv,
        density_conv: scf_density_conv,
        gc_rotation: None,
        jk_digest: None,
        gc_kernel: None,
    };
    let rhf = py
        .detach(|| rhf_start(&sys, start, budget))
        .map_err(make_err)?;
    let cfg = ferric_ci::CasScfConfig {
        n_active,
        n_elec_active,
        n_core,
        grad_tol: casscf_grad_tol,
        energy_tol: casscf_energy_tol,
        max_iter: casscf_max_iter,
        max_step: casscf_max_step,
        ci_conv_thresh,
        ci_max_subspace,
        ci_max_iter,
        memory_budget_bytes: budget,
        canonicalize,
        integrals,
        optimizer,
        stability,
        stability_limits,
        ..Default::default()
    };
    let r = py
        .detach(|| ferric_ci::driver::casscf_on(&sys, &rhf, &cfg))
        .map_err(make_err)?;

    let cert = ferric_core::certificate::with_anchor_envelope(
        ferric_ci::certificate::casscf_certificate_prefixed(&r, &cfg, "casscf_")
            .with_build(build_stamp()),
        "CASSCF",
        mol,
        &basis_set.inner,
        None,
    );
    if !r.converged {
        crate::emit_runtime_warning(
            py,
            ferric_ci::certificate::casscf_unconverged_warning_prefixed(&r, &cfg, "casscf_"),
        );
    }
    if let Some(st) = r.stability.as_ref() {
        if st.verdict() == ferric_scf::stability::StabilityVerdict::Unstable {
            crate::emit_runtime_warning(
                py,
                format!(
                    "CASSCF point is a saddle: {} (casscf_stability=\"follow\" steps down it)",
                    st.summary()
                ),
            );
        }
    }
    Ok(PyCasScfResult {
        e_total: r.e_total,
        e_core: r.e_core,
        rhf_energy: rhf.energy,
        n_determinants: r.n_determinants,
        iterations: r.iterations,
        grad_norm: r.grad_norm,
        converged: r.converged,
        ci_residual_norm: r.ci_residual_norm,
        root_changes: r.root_changes,
        n_core,
        integrals: r.integrals.as_str().to_string(),
        auxbasis: r.integrals.aux().map(str::to_string),
        stability_lowest_eigenvalue: r.stability.as_ref().map(|s| s.lowest_eigenvalue),
        stability_verdict: r
            .stability
            .as_ref()
            .map(|s| s.verdict().label().to_string()),
        stability_follow_steps: r.stability.as_ref().map_or(0, |s| s.follow_steps),
        n_alpha_str: ferric_ci::strings::enumerate_strings(n_active, n_elec_active.0).len(),
        n_beta_str: ferric_ci::strings::enumerate_strings(n_active, n_elec_active.1).len(),
        ci: r.ci_vector,
        dm1: r.rdms.dm1,
        dm2: r.rdms.dm2,
        mo_coeff: r.mo_coeff,
        mo_energy: r.mo_energy,
        certificate_data: cert,
    })
}

#[pyclass(frozen)]
#[pyo3(name = "Nevpt2Result")]
struct PyNevpt2Result {
    #[pyo3(get)]
    e_corr: f64,
    #[pyo3(get)]
    e_total: f64,
    #[pyo3(get)]
    e_reference: f64,
    #[pyo3(get)]
    reference: String,
    #[pyo3(get)]
    rhf_energy: f64,
    #[pyo3(get)]
    reference_iterations: usize,
    #[pyo3(get)]
    reference_grad_norm: Option<f64>,
    /// Lowest CI-relaxed orbital Hessian eigenvalue of the CASSCF reference
    /// (Ha); `None` on a CAS-CI reference or with `casscf_stability="off"`.
    #[pyo3(get)]
    reference_stability_lowest_eigenvalue: Option<f64>,
    #[pyo3(get)]
    ci_residual_norm: f64,
    #[pyo3(get)]
    n_core: usize,
    #[pyo3(get)]
    n_active: usize,
    #[pyo3(get)]
    n_virtual: usize,
    energies: ferric_ci::Nevpt2Classes,
    norms: ferric_ci::Nevpt2Classes,
    mo_coeff: Array2<f64>,
    mo_energy: Vec<f64>,
    certificate_data: Certificate,
}

fn classes_dict<'py>(
    py: Python<'py>,
    c: &ferric_ci::Nevpt2Classes,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    for (name, v) in ferric_ci::Nevpt2Classes::NAMES.iter().zip(c.to_array()) {
        d.set_item(*name, v)?;
    }
    Ok(d)
}

stored_method_result!(PyNevpt2Result, total_energy: e_total, certificate: certificate_data);

#[pymethods]
impl PyNevpt2Result {
    /// Validation certificate (schema of `RhfResult.certificate`).
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Class energies (Ha), keyed by PySCF's names `Sr`, `Si`, `Sijrs`,
    /// `Sijr`, `Srsi`, `Srs`, `Sij`, `Sir`.
    #[getter]
    fn energies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        classes_dict(py, &self.energies)
    }
    /// Class norms (sum of the perturber norms over every label).
    #[getter]
    fn norms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        classes_dict(py, &self.norms)
    }
    /// Orbitals used: canonical core and virtual columns, the reference's
    /// active columns.
    #[getter]
    fn mo_coeff<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.mo_coeff.clone().into_pyarray(py)
    }
    /// Diagonal of `F^I + F^A` in `mo_coeff` (Ha).
    #[getter]
    fn mo_energy<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.mo_energy.clone().into_pyarray(py)
    }
    fn __repr__(&self) -> String {
        format!(
            "Nevpt2Result(e_total={:.10}, e_corr={:.10}, reference={})",
            self.e_total, self.e_corr, self.reference
        )
    }
}

/// Strongly contracted NEVPT2 (Angeli et al., JCP 117, 9138 (2002)) on
///     a CASSCF (``reference="casscf"``, the ``run_casscf`` settings) or CAS-CI
///     (``reference="casci"``, on the canonical RHF orbitals) reference from
///     the exact-J/K RHF; ``casscf_optimizer``, ``casscf_integrals``,
///     ``casscf_auxbasis``, ``casscf_stability`` and its limits as in ``run_casscf`` (``"ri"`` also density-fits the
///     SC-NEVPT2 integrals, and is refused with ``reference="casci"``). Dyall
///     zeroth-order Hamiltonian; core and virtual
///     orbitals canonical in ``F^I + F^A``, as PySCF ``mrpt.NEVPT``, degenerate
///     ones along the molecule's symmetry axes (PySCF with ``symmetry=True``). Raises
///     when the reference does not converge, for ``n_alpha != n_beta``, and
///     when the memory budget cannot hold the dense AO integrals and the
///     ``n_active**6`` intermediates. Single root.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, n_active, n_elec_active, n_core=None, reference="casscf", casscf_grad_tol=1e-7, casscf_energy_tol=1e-12, casscf_max_iter=300, casscf_max_step=0.2, ci_conv_thresh=1e-10, ci_max_subspace=50, ci_max_iter=200, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, casscf_integrals="auto", casscf_integral_thresh=None, casscf_optimizer="ah", casscf_auxbasis=None, casscf_stability="follow", casscf_stability_max_iter=None, casscf_stability_max_subspace=None))]
#[allow(clippy::too_many_arguments)]
fn run_nevpt2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    n_active: usize,
    n_elec_active: (usize, usize),
    n_core: Option<usize>,
    reference: &str,
    casscf_grad_tol: f64,
    casscf_energy_tol: f64,
    casscf_max_iter: usize,
    casscf_max_step: f64,
    ci_conv_thresh: f64,
    ci_max_subspace: usize,
    ci_max_iter: usize,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    casscf_integrals: &str,
    casscf_integral_thresh: Option<f64>,
    casscf_optimizer: &str,
    casscf_auxbasis: Option<&str>,
    casscf_stability: &str,
    casscf_stability_max_iter: Option<usize>,
    casscf_stability_max_subspace: Option<usize>,
) -> PyResult<PyNevpt2Result> {
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let integrals = ferric_ci::casscf::CasScfIntegrals::parse_config_str(
        casscf_integrals,
        casscf_integral_thresh,
        casscf_auxbasis,
    )
    .map_err(|e| make_err(format!("run_nevpt2: casscf_{e}")))?;
    let optimizer = ferric_ci::CasScfOptimizer::parse_config_str(casscf_optimizer)
        .map_err(|e| make_err(format!("run_nevpt2: casscf_{e}")))?;
    let stability = ferric_ci::CasScfStabilityMode::parse_config_str(casscf_stability)
        .map_err(|e| make_err(format!("run_nevpt2: casscf_{e}")))?;
    let on = ferric_ci::driver::Nevpt2On::parse_config_str(reference)
        .map_err(|e| make_err(format!("run_nevpt2: {e}")))?;
    let stability_limits = crate::scf::stability_limits(
        "casscf_",
        on != ferric_ci::driver::Nevpt2On::Casci
            && stability != ferric_ci::CasScfStabilityMode::Off,
        casscf_stability_max_iter,
        casscf_stability_max_subspace,
    )?;
    let sys = prepare(py, mol, basis_set)?;
    let mol = sys.mol();
    let n_core = match n_core {
        Some(s) => s,
        None => {
            ferric_ci::driver::default_n_core(mol.nelec() as usize, n_elec_active, "run_nevpt2")
                .map_err(make_err)?
        }
    };
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let start = ScfStart {
        max_iter: scf_max_iter,
        energy_conv: scf_energy_conv,
        density_conv: scf_density_conv,
        gc_rotation: None,
        jk_digest: None,
        gc_kernel: None,
    };
    let rhf = py
        .detach(|| rhf_start(&sys, start, budget))
        .map_err(make_err)?;
    let cfg = ferric_ci::CasScfConfig {
        n_active,
        n_elec_active,
        n_core,
        grad_tol: casscf_grad_tol,
        energy_tol: casscf_energy_tol,
        max_iter: casscf_max_iter,
        max_step: casscf_max_step,
        ci_conv_thresh,
        ci_max_subspace,
        ci_max_iter,
        memory_budget_bytes: budget,
        integrals,
        optimizer,
        stability,
        stability_limits,
        ..Default::default()
    };
    let run = py
        .detach(|| ferric_ci::driver::nevpt2_on(&sys, &rhf, on, &cfg))
        .map_err(make_err)?;
    let cert = ferric_core::certificate::with_anchor_envelope(
        ferric_ci::certificate::nevpt2_certificate(on, &cfg, run.reference_stability.as_ref())
            .with_build(build_stamp()),
        "SC-NEVPT2",
        mol,
        &basis_set.inner,
        None,
    );
    let stability_lambda = run
        .reference_stability
        .as_ref()
        .map(|s| s.lowest_eigenvalue);
    let (r, iterations, grad_norm) = (
        run.result,
        run.reference_iterations,
        run.reference_grad_norm,
    );
    Ok(PyNevpt2Result {
        e_corr: r.e_corr,
        e_total: r.e_reference + r.e_corr,
        e_reference: r.e_reference,
        reference: on.as_str().to_string(),
        rhf_energy: rhf.energy,
        reference_iterations: iterations,
        reference_grad_norm: grad_norm,
        reference_stability_lowest_eigenvalue: stability_lambda,
        ci_residual_norm: r.ci_residual_norm,
        n_core: r.n_core,
        n_active: r.n_active,
        n_virtual: r.n_virtual,
        energies: r.energies,
        norms: r.norms,
        mo_coeff: r.mo_coeff,
        mo_energy: r.mo_energy,
        certificate_data: cert,
    })
}

/// Canonical orbitals of one Fock block, as CASSCF and SC-NEVPT2 form them.
///     ``fock`` is the AO Fock matrix and ``c_block`` (``nbasis x n``) the
///     orbitals spanning the block. Returns ``(orbitals, energies)``, energies
///     ascending. Orbitals within 1e-6 Ha of their neighbour are one degenerate
///     group, turned to lie along the molecule's own symmetry axes, so the
///     result does not depend on the input orbitals or the thread count.
#[pyfunction]
fn canonical_orbitals<'py>(
    py: Python<'py>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    fock: PyReadonlyArray2<'py, f64>,
    c_block: PyReadonlyArray2<'py, f64>,
) -> PyResult<OrbitalsAndEnergies<'py>> {
    let sys = prepare(py, mol, basis_set)?;
    let (f, c) = (fock.as_array().to_owned(), c_block.as_array().to_owned());
    let n = sys.basis().nbasis();
    if f.dim() != (n, n) || c.nrows() != n {
        return Err(crate::errors::input_err(format!(
            "canonical_orbitals: fock {:?} and c_block {:?} need nbasis = {n} rows",
            f.dim(),
            c.dim()
        )));
    }
    let (c, e) = py
        .detach(|| {
            let f_block = c.t().dot(&f).dot(&c);
            let u = ferric_ci::canonical::BlockCanonicalizer::new(sys.mol(), sys.basis())
                .rotation(f_block.view(), c.view())?;
            let e = u.t().dot(&f_block).dot(&u).diag().to_owned();
            Ok::<_, ferric_core::FerricError>((c.dot(&u), e))
        })
        .map_err(make_err)?;
    Ok((c.into_pyarray(py), e.into_pyarray(py)))
}

/// Register `run_casci`, `run_casscf`, `run_nevpt2` and their result classes.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_casci, m)?)?;
    m.add_class::<PyCasCiResult>()?;
    m.add_function(wrap_pyfunction!(run_casscf, m)?)?;
    m.add_class::<PyCasScfResult>()?;
    m.add_function(wrap_pyfunction!(run_nevpt2, m)?)?;
    m.add_class::<PyNevpt2Result>()?;
    m.add_function(wrap_pyfunction!(canonical_orbitals, m)?)
}
