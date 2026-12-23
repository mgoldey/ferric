//! RHF, UHF, ROHF drivers: moved verbatim from `lib.rs`.

use super::*;
use crate::reference_file::DriverError;
use ferric_scf::options::entry::{ScfEntryPoint, ScfKwargs};
use ferric_scf::options::{Guess, ScfOptions, TrahTrigger};

// ── RHF ──

/// Default SCF iteration cap of every Python `run_*` that takes `max_iter`:
/// the Rust `RhfConfig` default itself, so the two cannot drift apart
/// (they did: Python was 100, Rust 200, until 2026-10-13).
pub(crate) fn default_scf_max_iter() -> usize {
    RhfConfig::default().max_iter
}

/// Emit a `RuntimeWarning`. If warnings are turned into errors (`-W error`)
/// the warn call returns Err; that is IGNORED on purpose so a diagnostic can
/// never change control flow (the result is never lost, the SCF still runs).
pub(crate) fn emit_runtime_warning(py: Python<'_>, msg: String) {
    let msg = std::ffi::CString::new(msg.replace('\0', " ")).expect("NUL removed");
    let _ = PyErr::warn(
        py,
        &py.get_type::<pyo3::exceptions::PyRuntimeWarning>(),
        &msg,
        1,
    );
}

/// Resolve a renamed keyword that is kept as a deprecated alias: the old name
/// (`old_name`, a released spelling) still works but warns; passing both is a
/// `ValueError`. Returns the effective value.
pub(crate) fn alias_kwarg<T>(
    py: Python<'_>,
    driver: &str,
    old_name: &str,
    new_name: &str,
    old: Option<T>,
    new: Option<T>,
) -> PyResult<Option<T>> {
    match (old, new) {
        (Some(_), Some(_)) => Err(crate::errors::input_err(format!(
            "{driver}: `{old_name}` is a deprecated alias of `{new_name}`; pass only `{new_name}`"
        ))),
        (Some(v), None) => {
            let msg = std::ffi::CString::new(format!(
                "{driver}: `{old_name}` is deprecated, use `{new_name}`"
            ))
            .expect("no NUL in a formatted name");
            // Not swallowed: under `-W error` the deprecation must raise.
            PyErr::warn(
                py,
                &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
                &msg,
                2,
            )?;
            Ok(Some(v))
        }
        (None, v) => Ok(v),
    }
}

/// The advisory `energy_conv` noise-floor check of one SCF entry point: the
/// function name the warning names, the solver family whose floor applies,
/// and whether the caller set `energy_conv` (the default never warns).
/// [`Self::before_scf`] runs once before the SCF, [`Self::after_hooked_scf`]
/// after a hooked one.
#[derive(Clone, Copy)]
pub(crate) struct NoiseFloorCheck<'a> {
    pub(crate) fname: &'a str,
    pub(crate) family: ferric_scf::noise_floor::SolverFamily,
    pub(crate) user_set: bool,
}

impl NoiseFloorCheck<'_> {
    /// Warn, once and before the SCF starts, when a USER-SUPPLIED
    /// `energy_conv` is below the estimated noise floor of `dE` for this
    /// system (issue #410). Purely advisory: the threshold is not clamped and
    /// the SCF is unchanged.
    pub(crate) fn before_scf(
        &self,
        py: Python<'_>,
        mol: &ferric_core::mol::Molecule,
        prep: &PreparedBasis,
        config: &RhfConfig,
    ) {
        if !self.user_set {
            return;
        }
        if let Some(text) =
            ferric_scf::noise_floor::energy_conv_warning(mol, prep.nbasis(), config, self.family)
        {
            emit_runtime_warning(py, format!("{}: {text}", self.fname));
        }
    }

    /// After a hooked SCF: warn when the hook's noise-floor term (`hook_term`,
    /// [`ferric_scf::noise_floor::hook_floor_term`]) puts a USER-SUPPLIED
    /// `energy_conv` below the floor that [`Self::before_scf`] judged it
    /// against. A zero term never warns.
    pub(crate) fn after_hooked_scf(
        &self,
        py: Python<'_>,
        mol: &ferric_core::mol::Molecule,
        prep: &PreparedBasis,
        config: &RhfConfig,
        hook_term: f64,
    ) {
        if !self.user_set {
            return;
        }
        if let Some(text) = ferric_scf::noise_floor::hook_energy_conv_warning(
            mol,
            prep.nbasis(),
            config,
            self.family,
            hook_term,
        ) {
            emit_runtime_warning(py, format!("{}: {text}", self.fname));
        }
    }
}

/// Human-readable SCF exit line: exit reason, iterations, final residuals vs
/// thresholds and the unmet gate criteria. Shared by `RhfResult.convergence_summary`
/// and the non-convergence `RuntimeWarning` of `run_rhf`.
pub(crate) fn scf_exit_summary(r: &ScfResult) -> String {
    let head = format!("SCF exit {:?} after {} iterations", r.exit, r.iterations);
    match r.convergence {
        Some(c) => format!("{head}; last {}", c.describe()),
        None => format!("{head}; no per-iteration convergence record"),
    }
}

/// The stationarity tolerance the solver judged `one_step_energy_drop`
/// against ([`ferric_scf::result::stationarity_tol`]): the energy and density
/// thresholds the SCF ran with, the basis size and the widest orbital-energy
/// span of either spin. `None` without a convergence record.
pub(crate) fn scf_stationarity_tol(r: &ScfResult) -> Option<f64> {
    let c = r.convergence?;
    let span = ferric_scf::result::eps_span;
    let span = span(&r.eps_alpha).max(r.eps_beta.as_deref().map_or(0.0, span));
    Some(ferric_scf::result::stationarity_tol(
        c.energy_conv,
        c.density_conv,
        r.mos_alpha.nrows(),
        span,
    ))
}

/// Orbitals kept and basis functions dropped by the SCF that returned `c`.
pub(crate) fn retained_and_dropped(c: &Array2<f64>) -> PyResult<(usize, usize)> {
    let kept = ferric_core::orbitals::retained_mo_count(c).map_err(make_err)?;
    Ok((kept, c.nrows() - kept))
}

/// Result of a closed-shell RHF (or `run_ksdft` KS-DFT) calculation.
#[pyclass(frozen)]
#[pyo3(name = "RhfResult")]
pub(crate) struct PyRhfResult {
    /// Total SCF energy in Hartree (electronic + nuclear repulsion).
    #[pyo3(get)]
    pub(crate) energy: f64,
    /// Whether the SCF met both the energy and density convergence thresholds.
    #[pyo3(get)]
    pub(crate) converged: bool,
    /// Number of SCF iterations run.
    #[pyo3(get)]
    pub(crate) iterations: usize,
    /// Number of unique two-electron integral quartets actually computed
    /// (reflects Schwarz/QQR screening; lower than the naive N^4 count).
    #[pyo3(get)]
    pub(crate) computed_quartets: usize,
    /// The solve, shared (`Arc`): a function that takes this result as a
    /// reference and releases the GIL clones the `Arc`, not the arrays
    /// (ARCHITECTURE.md roadmap item 13). `density()` and
    /// `orbital_energies()` read its `density_total` and `eps_alpha`.
    pub(crate) scf_data: Arc<ScfResult>,
    /// The SCF settings this result was solved with. `hirshfeld_charges`
    /// solves its free-atom proatoms with the same settings, as ferric-cli does.
    pub(crate) scf_config: Arc<RhfConfig>,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
    /// `dE/dR` (natoms x 3, Hartree/Bohr) when solved with `with_gradient=True`.
    pub(crate) gradient_data: Option<Array2<f64>>,
    /// The DF-guess decision and pre-stage outcome (`df_guess` getter).
    pub(crate) df_guess_info: Option<DfGuessInfo>,
}

stored_method_result!(PyRhfResult, total_energy: energy, certificate: certificate_data);

/// A closed-shell run's DF-guess decision and, when the pre-stage ran, its
/// outcome: the `df_guess` getter of `RhfResult` and `DftResult`.
#[derive(Clone, Debug)]
pub(crate) struct DfGuessInfo {
    pub(crate) plan: ferric_scf::ladder::DfGuessPlan,
    pub(crate) pre: Option<ferric_scf::ladder::DfGuessed<()>>,
}

impl DfGuessInfo {
    /// The decision of a solve that never runs the pre-stage (a hooked
    /// solve; `plan` names why).
    pub(crate) fn without_pre_stage(plan: ferric_scf::ladder::DfGuessPlan) -> Self {
        Self { plan, pre: None }
    }
}

/// Decide the DF-guess pre-stage of `config` on `mol` for `who`'s `df_guess=`
/// (`requested`); `caller_blocker` is a condition of the call itself (a Fock
/// hook, [`hook_blocker`]). An explicit `True` that cannot apply is a ValueError.
pub(crate) fn plan_df_guess(
    who: &str,
    requested: Option<bool>,
    config: &RhfConfig,
    mol: &Molecule,
    caller_blocker: Option<&str>,
) -> PyResult<ferric_scf::ladder::DfGuessPlan> {
    Ok(decide_df_guess(
        who,
        requested,
        config,
        mol,
        caller_blocker,
    )?)
}

/// [`plan_df_guess`] as a [`DriverError`] (an input error: a `ValueError`),
/// so a driver can decide inside its GIL-free compute.
fn decide_df_guess(
    who: &str,
    requested: Option<bool>,
    config: &RhfConfig,
    mol: &Molecule,
    caller_blocker: Option<&str>,
) -> Result<ferric_scf::ladder::DfGuessPlan, DriverError> {
    ferric_scf::ladder::DfGuessPlan::decide(requested, config, mol, None, caller_blocker)
        .map_err(|e| DriverError::Reference(format!("{who}: {e}")))
}

/// The DF-guess plan of the reference SCF a correlated driver `who` solves
/// itself, for its `scf_df_guess=` keyword: `run_rhf`'s `df_guess` rule
/// ([`plan_df_guess`]) on the reference config. `None` runs the pre-stage
/// where it applies, `False` never, `True` requires it (a `ValueError`
/// naming the blocker: an open shell, fitted J/K, ...).
pub(crate) fn reference_plan(
    who: &str,
    scf_df_guess: Option<bool>,
    config: &RhfConfig,
    mol: &Molecule,
) -> Result<ferric_scf::ladder::DfGuessPlan, DriverError> {
    reference_plan_for(who, scf_df_guess, config, mol, false)
}

/// [`reference_plan`] of a driver whose reference is unrestricted when
/// `unrestricted` (an explicit UHF/UKS reference of a closed shell included):
/// the pre-stage is then blocked, as on an open shell
/// ([`ferric_scf::ladder::DF_GUESS_CLOSED_SHELL`]).
pub(crate) fn reference_plan_for(
    who: &str,
    scf_df_guess: Option<bool>,
    config: &RhfConfig,
    mol: &Molecule,
    unrestricted: bool,
) -> Result<ferric_scf::ladder::DfGuessPlan, DriverError> {
    let blocker = unrestricted.then_some(ferric_scf::ladder::DF_GUESS_CLOSED_SHELL);
    decide_df_guess(who, scf_df_guess, config, mol, blocker)
}

/// The `df_guess` getter's dict: `{"ran", "reason", "aux", "df_iterations",
/// "df_converged", "df_energy", "fallback"}`. `ran` is whether the exact SCF
/// started from the pre-stage's density; `reason` says why not when it did
/// not run.
pub(crate) fn df_guess_dict(
    py: Python<'_>,
    info: Option<&DfGuessInfo>,
) -> PyResult<Option<Py<pyo3::types::PyDict>>> {
    let Some(info) = info else {
        return Ok(None);
    };
    let d = pyo3::types::PyDict::new(py);
    let pre = info.pre.as_ref();
    let ran = pre.is_some_and(|p| !p.skipped && p.fallback.is_none());
    let reason = match pre {
        Some(p) if p.skipped => p.skip_reason.clone(),
        Some(p) => p.fallback.clone(),
        None => info.plan.reason.clone(),
    };
    d.set_item("ran", ran)?;
    d.set_item("reason", reason)?;
    d.set_item("aux", &info.plan.aux)?;
    d.set_item("df_iterations", pre.map_or(0, |p| p.df_iterations))?;
    d.set_item("df_converged", pre.is_some_and(|p| p.df_converged))?;
    d.set_item("df_energy", pre.filter(|_| ran).map(|p| p.df_energy))?;
    d.set_item("fallback", pre.and_then(|p| p.fallback.clone()))?;
    Ok(Some(d.unbind()))
}

#[pymethods]
impl PyRhfResult {
    /// Molecular orbitals the SCF kept. Below the number of basis functions
    /// when the basis is nearly linearly dependent; the MO columns after
    /// these are zero and carry the placeholder energy 1e6.
    #[getter]
    fn n_retained(&self) -> PyResult<usize> {
        retained_and_dropped(&self.scf_data.mos_alpha).map(|(kept, _)| kept)
    }
    /// Basis functions the SCF dropped as linearly dependent: 0 for a
    /// well-conditioned basis. When it is not 0 the certificate's `lindep`
    /// entry gives the cutoff and the smallest overlap eigenvalue kept.
    #[getter]
    fn n_dropped(&self) -> PyResult<usize> {
        retained_and_dropped(&self.scf_data.mos_alpha).map(|(_, dropped)| dropped)
    }
    /// The DF-guess pre-stage (`df_guess=`): `{"ran", "reason", "aux",
    /// "df_iterations", "df_converged", "df_energy", "fallback"}`. `ran`
    /// says whether the exact SCF started from the density-fitted
    /// pre-stage's density, `reason` why not, and `iterations` counts the
    /// exact stage only. `None` for a result that never decided (a solve
    /// other than run_rhf's).
    #[getter]
    fn df_guess(&self, py: Python<'_>) -> PyResult<Option<Py<pyo3::types::PyDict>>> {
        df_guess_dict(py, self.df_guess_info.as_ref())
    }
    #[doc = alias_doc!(energy)]
    #[getter]
    fn total_energy(&self) -> f64 {
        crate::method_result::total_energy_getter(self)
    }
    /// Validation certificate of this result (the dict form of
    /// `ferric_core::certificate::Certificate`): `capability`, `build`,
    /// `grade` (`"proven"`, `"proven_narrow"`, `"smoke"`, `"spike"`, `"stub"`
    /// or `"ungraded"`, from the `method.kind` matrix of the validation page;
    /// an unconverged SCF is `"ungraded"`), `grade_source`, `measured_error`,
    /// `approximations` (`[{"name", "detail"}]`: RI-J/RI-K, LinK/COSX, XC
    /// grid, level shift, ECP, embedding, solvation), `precision` and
    /// `warnings` (one per element, basis or functional outside the solver's
    /// energy anchor among them; those do not change the grade).
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Analytic nuclear gradient `dE/dR` as an (natoms, 3) array in
    /// Hartree/Bohr, rows in the Molecule's atom order; `None` unless the
    /// result came from `run_rhf(..., with_gradient=True)`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.gradient_data
            .as_ref()
            .map(|g| PyArray2::from_array(py, g))
    }
    /// The converged AO-basis density matrix as a 2D numpy array (n_bf × n_bf).
    fn density<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.scf_data.density_total)
    }
    /// Molecular orbital energies (Hartree) as a 1D numpy array: occupied, then
    /// virtual, each block ascending (the whole list too, unless maximum
    /// overlap held a non-aufbau state).
    fn orbital_energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.scf_data.eps_alpha.clone())
    }
    /// MO coefficient matrix C (n_bf × n_mo), column k = MO k in the order of
    /// `orbital_energies()` — the same matrix the Rust post-HF drivers consume.
    fn mo_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.scf_data.mos_alpha)
    }
    /// The COSX final-grid pass (`cosx_final_pass=` / `cosx_final_grid=`):
    /// `{"e_scf_grid", "e_final", "npts_scf_grid", "npts_final_grid",
    /// "delta_k", "delta_j", "gradient_differentiates"}`, or `None` when no
    /// pass ran. `energy` is `e_final` when it ran. `delta_k` is the
    /// final-grid exchange correction; `delta_j` the RIJCOSX exact-J
    /// correction (`None` without RI-J); `e_final = e_scf_grid + delta_k +
    /// (delta_j or 0)`.
    #[getter]
    fn cosx_final_pass(&self, py: Python<'_>) -> PyResult<Option<Py<pyo3::types::PyDict>>> {
        cosx_final_dict(py, self.scf_data.cosx_final)
    }
    /// The secondary-basis guess (`guess_basis=`): `{"basis", "projection",
    /// "iterations", "energy", "nbasis_guess", "nbasis_target", "converged",
    /// "unconverged_reason", "used_as_guess"}` describing the secondary SCF,
    /// or `None` when no secondary-basis guess ran.
    #[getter]
    fn guess_basis(&self, py: Python<'_>) -> PyResult<Option<Py<pyo3::types::PyDict>>> {
        guess_basis_dict(py, self.scf_data.guess_basis.as_ref())
    }
    /// Precision provenance of this SCF: `{"precision": "f64", "counter_scope": "process", "kernels": []}`
    /// for an all-f64 run; otherwise one entry per mixed-precision kernel that
    /// was allowed or ran (`kernel`, `requested`, `mode`, `device` (`None`
    /// unless `calls_mixed > 0`), `calls_mixed`, `calls_f64_fallback`,
    /// `ladder`, `error_bound`). `counter_scope = "process"`: the counts are
    /// process-wide, so a concurrent calculation in this process is counted
    /// too (sequential runs are exact). See `configure_precision`.
    #[getter]
    fn precision(&self, py: Python<'_>) -> PyResult<PyObject> {
        precision_dict(py, &self.scf_data.precision)
    }
    /// Validation certificate of this result (the dict form of
    /// `ferric_core::certificate::Certificate`): `capability`, `build`,
    /// `grade` (`"proven"`, `"proven_narrow"`, `"smoke"`, `"spike"`, `"stub"`
    /// or `"ungraded"`, from the `method.kind` matrix of the validation page;
    /// an unconverged SCF is `"ungraded"`), `grade_source`, `measured_error`,
    /// `approximations` (`[{"name", "detail"}]`: RI-J/RI-K, LinK/COSX, XC
    /// Storage precision of the RI-J tensor the SCF actually used: `"f32"`
    /// (the default) or `"f64"`, or `None` when J was not density-fitted.
    #[getter]
    fn ri_j_precision(&self) -> Option<&'static str> {
        self.scf_data.ri_j_precision().map(|p| p.as_str())
    }
    /// Storage precision of the RI-K dressed tensor the SCF actually used:
    /// `"f64"` (the default) or `"f32"`, or `None` when K was not
    /// density-fitted.
    #[getter]
    fn ri_k_precision(&self) -> Option<&'static str> {
        self.scf_data.ri_k_precision().map(|p| p.as_str())
    }
    /// First-order energy change (Hartree) of one plain Roothaan step from the
    /// converged density, `Tr[F[D] (D' - D)]` with `D'` the aufbau density of
    /// the final `F[D]`. It is `<= 0` and zero (to rounding) only at a
    /// stationary aufbau state; a value below `-stationarity_tol` marks a
    /// converged exit that is not a stationary point (the solver also warns).
    /// `None` when the exit is not an aufbau convergence (not converged, MOM,
    /// Fermi smearing, `fractional_occ`, `irrep_nelec`, or no record).
    #[getter]
    fn one_step_energy_drop(&self) -> Option<f64> {
        self.scf_data
            .convergence
            .and_then(|c| c.one_step_energy_drop)
    }
    /// The tolerance `one_step_energy_drop` is judged against:
    /// `energy_conv + span * (nbasis * density_conv)^2`, with `span` the
    /// orbital-energy range of the final Fock matrix. `None` without a
    /// convergence record.
    #[getter]
    fn stationarity_tol(&self) -> Option<f64> {
        scf_stationarity_tol(&self.scf_data)
    }
    /// SCF exit reason: the `ScfExit` variant name (`"Converged"`,
    /// `"Stalled"`, `"Diverged"`, `"MaxIter"`, `"NotCertified"`). `converged=False` with
    /// `"MaxIter"` means the iteration cap (`max_iter`) was reached; the final
    /// residuals below say how far from the thresholds the run was.
    #[getter]
    fn exit_reason(&self) -> String {
        format!("{:?}", self.scf_data.exit)
    }
    /// |E - E_prev| (Hartree) as judged by the convergence gate at the final
    /// iteration (lags the returned density by one step at MaxIter), or `None` if this
    /// result carries no convergence record.
    #[getter]
    fn final_de(&self) -> Option<f64> {
        self.scf_data.convergence.map(|c| c.de)
    }
    /// RMS density change the gate judged at the final iteration (the primary gate,
    /// compared against `density_conv`), or `None`.
    #[getter]
    fn final_dp_rms(&self) -> Option<f64> {
        self.scf_data.convergence.map(|c| c.dp_rms)
    }
    /// Max-element density change the gate judged at the final iteration (gated at
    /// `10 * density_conv`), or `None`.
    #[getter]
    fn final_dp_max(&self) -> Option<f64> {
        self.scf_data.convergence.map(|c| c.dp_max)
    }
    /// Max |FDS - SDF| (DIIS commutator) at the last iteration. Diagnostic
    /// only: it is never a convergence gate. `None` if not recorded.
    #[getter]
    fn final_diis_err_max(&self) -> Option<f64> {
        self.scf_data.convergence.map(|c| c.err_max)
    }
    /// `(energy_conv, density_conv)` this SCF was judged against, or `None`.
    #[getter]
    fn conv_thresholds(&self) -> Option<(f64, f64)> {
        self.scf_data
            .convergence
            .map(|c| (c.energy_conv, c.density_conv))
    }
    /// Names of the gate criteria the final iteration did NOT meet, a subset of
    /// `["dp_rms", "dp_max", "dE", "err_max"]` (empty when all were met), or
    /// `None` if no convergence record. `"err_max"` appears only when
    /// ADIIS/EDIIS stalled: the density settled while the DIIS error was still
    /// above `diis_switch_thresh`, the exit was refused and the run restarted on
    /// Pulay DIIS (that restart is also named in `convergence_summary`). A run
    /// can have `converged=False` with an empty list only when it stopped for
    /// another reason (`exit_reason`).
    #[getter]
    fn unmet_criteria(&self) -> Option<Vec<&'static str>> {
        self.scf_data.convergence.map(|c| c.unmet())
    }
    /// One-line human summary of the SCF exit: reason, iteration count and the
    /// final residuals against their thresholds. This is the text of the
    /// `RuntimeWarning` `run_rhf` emits when the SCF does not converge.
    #[getter]
    fn convergence_summary(&self) -> String {
        scf_exit_summary(&self.scf_data)
    }
    fn __repr__(&self) -> String {
        format!(
            "RhfResult(energy={:.10}, converged={})",
            self.energy, self.converged
        )
    }
    fn __str__(&self) -> String {
        format!(
            "RHF Energy: {:.10} Ha (converged: {}, {} iterations)",
            self.energy, self.converged, self.iterations
        )
    }
}

/// `trah_trigger` must be a positive finite DIIS-error threshold
/// ([`TrahTrigger::new`]); a `ValueError` carrying its message otherwise.
pub(crate) fn check_trah_trigger(t: Option<f64>) -> PyResult<Option<TrahTrigger>> {
    t.map(TrahTrigger::new)
        .transpose()
        .map_err(crate::errors::input_err)
}

/// The `guess=` kwarg as parsed by [`parse_guess`] (`true` = SAD/MINAO).
pub(crate) fn guess_from_use_sad(use_sad_guess: bool) -> Guess {
    if use_sad_guess {
        Guess::Sad
    } else {
        Guess::Core
    }
}

/// The one keyword-to-[`ScfOptions`] step of the six SCF entry points
/// (`run_rhf` / `run_uhf` / `run_rohf` here, `run_dft` / `run_uks` /
/// `run_roks` in `dft.rs`): each parses its keywords into `kw` in its own
/// order (which fixes the first error of a call with several bad ones), then
/// calls this. The per-entry-point policy (Kohn-Sham JK-fit defaults, the
/// RIJCOSX rule, the knobs a solver cannot honour) is
/// [`ScfEntryPoint::options`]; a refusal is a `ValueError` (the signatures do
/// not offer a refused knob, so it is a backstop).
pub(crate) fn scf_options_from_kwargs(
    entry: ScfEntryPoint,
    kw: ScfKwargs<'_>,
) -> PyResult<ScfOptions> {
    entry.options(kw).map_err(crate::errors::input_err)
}

/// The knobs each SCF entry point refuses
/// (`ferric_scf::options::entry::ScfEntryPoint::refused`), as
/// `{"run_uhf": [(["diis"], reason), ...], ...}`: the Python keyword names
/// of each refused knob with the reason its solver cannot honour it. Private;
/// the signature-consistency test checks every entry point's signature
/// against it.
#[pyfunction]
pub(crate) fn _scf_refused(
) -> std::collections::BTreeMap<&'static str, Vec<(Vec<&'static str>, &'static str)>> {
    use ScfEntryPoint as E;
    [E::Rhf, E::Uhf, E::Rohf, E::Dft, E::Uks, E::Roks]
        .into_iter()
        .map(|e| {
            let refused = e
                .refused()
                .iter()
                .map(|(knob, reason)| (knob.python_names().to_vec(), *reason))
                .collect();
            (e.name(), refused)
        })
        .collect()
}

/// The non-convergence RuntimeWarning of `run_rhf` (no control-flow change).
pub(crate) fn warn_rhf_not_converged(
    py: Python<'_>,
    r: &ferric_scf::result::ScfResult,
    config: &RhfConfig,
) {
    if !r.converged {
        // No control-flow change: the caller still gets the best-effort
        // `RhfResult` with `converged=False`. The warning only names the exit,
        // iteration count and unmet criteria. If warnings are turned into errors
        // (`-W error`) the warn call returns Err; that is IGNORED on purpose so
        // the result is never lost.
        let msg = format!(
            "run_rhf: SCF did not converge: {}. Raise max_iter (this call used {}; default {}), or \
             pass level_shift / soscf / a different guess; see RhfResult.unmet_criteria.",
            scf_exit_summary(r),
            config.max_iter,
            default_scf_max_iter()
        );
        emit_runtime_warning(py, msg);
    }
}

/// Closed-shell RHF (also UHF/ROHF convergence aids apply to the open-shell
/// drivers). Exposes the full SCF knob set, matching the CLI `[scf]` TOML section
/// for parity — same names, same defaults, same units.
///
/// SCF controls and defaults (run_rhf / run_uhf / run_rohf):
///   max_iter        iteration cap, default 200 (the Rust `RhfConfig`
///                   default, read from it; was 100 before 2026-10-13). Reaching it returns `converged=False`
///                   (RHF; a RuntimeWarning names the unmet criteria and never raises, even under -W error), so a
///                   slow-but-draining SCF fails on the cap alone.
///   density_conv    RMS density change gate, default 1e-6. The max-element
///                   change is gated at 10x this. THE primary criterion.
///   energy_conv     |dE| per iteration, default 1e-3: a loose "not still
///                   descending" sanity bound, not a target. A value below
///                   the estimated noise floor of dE for the system (about
///                   0.0125*integral_thresh*nbf^2.25 Ha for closed-shell exact J/K,
///                   a few eps*|E| otherwise) is legal but is met only by chance;
///                   run_rhf / run_uhf / run_rohf then emit one RuntimeWarning
///                   before the SCF starts (never raised, nothing is clamped).
///   diis_size       DIIS subspace size, default 8.
/// After an RHF run, `exit_reason`, `final_dp_rms`, `final_dp_max`, `final_de`,
/// `final_diis_err_max`, `conv_thresholds`, `unmet_criteria` and
/// `convergence_summary` report where the SCF stopped.
///
/// Convergence aids:
///   level_shift     virtual-virtual block shift in Hartree (open-shell; 0.2 is a
///                   useful default for OH-like doublets at LDA/PBE). 0 = off.
///   mom_after_iter  Maximum-Overlap Method: pin the occupied set by AO-overlap
///                   after this many DIIS iters. 0 = aufbau throughout. Fixes
///                   occupied-set flip-flop non-convergence.
///   aurora          False (default). True turns on the AURORA auxiliary-curvature
///                   accelerator (closed-shell, RHF only): same fixed point as
///                   DIIS, measured as a speed-up (fewer J/K builds), not a
///                   convergence rescue. Same as the CLI `[scf] aurora`.
///   trah_trigger    None (default) = off. A positive DIIS-error threshold turns
///                   on the trust-region augmented-Hessian (TRAH) solver once the
///                   DIIS error drops below it (e.g. 1e-2). A convergence RESCUE:
///                   it wins iterations but costs wall time. Same as the CLI
///                   `[scf] trah_trigger`.
/// Fock builders:
///   k_builder       "direct" (default), "link" (LinK exchange) or "cosx"
///                   (seminumerical exchange, Coulomb operator only; CLI
///                   defaults for grid/fit/kernel — not exposed here).
///                   Honoured by RHF, UHF and ROHF alike.
///   df_j_aux        auxiliary basis name for density-fitted Coulomb (RI-J).
///   df_k_aux        auxiliary basis name for density-fitted exchange (RI-K);
///                   should be a JK-fit basis, not an MP2-fit basis.
///                   For either, "" / "exact" / "none" / "off" /
///                   "conventional" select conventional four-centre integrals
///                   (the same spellings run_dft accepts). Omitted = no DF.
///   ri_j_precision  storage of the RI-J three-index tensor: "f32" (default;
///                   f64 accumulation, half the memory) or "f64" (bit-identical
///                   to the default before 2026-11-07). Anything else raises
///                   ValueError. Ignored without RI-J. The result's
///                   `ri_j_precision` says what was used. Same as the CLI
///                   `[scf] ri_j_precision`; drivers with more than one
///                   iterative stage spell it `scf_ri_j_precision`. The
///                   geometry/frequency drivers default to "f64".
///   ri_k_precision  storage of the RI-K dressed three-index tensor: "f64" or
///                   "f32" (strict; None = "f64"). Both keep the
///                   packed triangle and contract K in f64; "f64" is bit-for-bit
///                   the former square f64 tensor, "f32" rounds each stored
///                   element once. Same as the CLI `[scf] ri_k_precision`.
/// External perturbation:
///   point_charges   list of (q, x, y, z) classical point charges (Hartree
///                   atomic units; coordinates in Bohr) added to the one-electron
///                   Hamiltonian and nuclear repulsion. None/empty = no charges.
///                   The ORDER of the list changes the one-electron potential
///                   only by summation roundoff (3e-15..1e-14 relative on 6458
///                   charges), and ferric does not reorder it. The converged
///                   energy moves by <= ~6e-12 Ha. A different SCF iteration
///                   count (64 vs 111) was seen on rc7 for a 6458-charge field
///                   at energy_conv=1e-10; on main it appears only when the
///                   closed-shell incremental Fock update is forced on
///                   (FERRIC_SCF_INCREMENTAL=1) below its noise floor, where
///                   the order also moves the energy by a few 1e-9 Ha (up to
///                   8e-9 measured). Main turns
///                   that update off when energy_conv < 1e4*integral_thresh or
///                   density_conv < 1e3*integral_thresh (1e-8 / 1e-9 at the
///                   default integral_thresh), and the energy_conv warning
///                   names the floor. The iteration-count dependence was
///                   observed and explained only for this function's closed-shell
///                   direct-J/K path; run_uhf and run_rohf use a separate
///                   open-shell incremental path and run_dft's default RI-J does
///                   not use the direct incremental path, so for those the
///                   order changes the potential by roundoff (same as above) and
///                   iteration counts were not measured.
///   smeared_charges list of (q, x, y, z, width) Gaussian-smeared classical
///                   charges (Hartree atomic units; coordinates and width in
///                   Bohr; width = 0 is a point charge, but use
///                   `point_charges=` for those instead). None/empty = no
///                   smeared charges.
///   external_field  uniform (Ex, Ey, Ez) electric field in Hartree atomic units.
///                   None = no field.
///   solvent         IEF-PCM implicit solvation: a dielectric constant
///                   (`solvent=78.4`) or a name (`solvent="water"`). None =
///                   vacuum. Without it, a ligand and its pocket each leave
///                   water for free, so burying an ionized group costs
///                   nothing -- on danuglipron/GLP-1R that overshoots the
///                   experimental binding free energy by 4.5x. An
///                   unrecognised name ERRORS rather than falling back to
///                   vacuum.
///   pcm_lebedev_order  tesserae per atomic sphere (a positive-weight
///                   Lebedev order: any grid_angular order except 74, 230,
///                   266; default 110). Lower is faster and coarser.
/// State selection:
///   stability_descent False (default). When True, check the converged RHF
///                   solution's stability and, if the INTERNAL (singlet)
///                   channel is a SADDLE of the orbital Hessian, follow the
///                   downhill eigenvector and re-converge, keeping the lowest
///                   state (`RhfConfig::check_stability` +
///                   `scf_stability_descent`).
///                   Costs one Davidson eigensolve per solve plus one SCF per
///                   descent taken. Needed where the default guess lands on a
///                   saddle: N2 at 1.6 Å/def2-SVP (19 mHa above the minimum).
///                   Same as the CLI `[scf] stability_descent`.
///                   Setting it also enables the EXTERNAL (RHF→UHF, triplet)
///                   check, whose verdict is PRINTED to stderr but is NOT
///                   descended along: that instability breaks spin symmetry,
///                   so no restricted re-convergence can reach the lower
///                   state — the remedy it names is to run `run_uhf` seeded
///                   from the triplet eigenvector. Stretched geometries are
///                   routinely internally stable and externally unstable
///                   (water at r(OH) = 2.0 Å / 6-31G: +1.97e-2 vs −3.07e-1).
/// Parse the `ri_k_precision` kwarg (strict: `"f32"` or `"f64"`; `None` =
/// the library default, `ferric_scf::df_k::RiKPrecision::DEFAULT`).
pub(crate) fn parse_ri_k_precision(
    s: Option<&str>,
) -> PyResult<Option<ferric_scf::df_k::RiKPrecision>> {
    s.map(ferric_scf::df_k::RiKPrecision::parse_config_str)
        .transpose()
        .map_err(crate::errors::input_err)
}

/// Strict parse of an `eri` / `scf_eri` kwarg (`"auto"`, `"direct"`,
/// `"incore"`); `None` is `"auto"`, the library default.
pub(crate) fn parse_eri(s: Option<&str>) -> PyResult<ferric_scf::incore_jk::EriMode> {
    s.map_or(Ok(ferric_scf::incore_jk::EriMode::Auto), |s| {
        ferric_scf::incore_jk::EriMode::parse_config_str(s)
            .map_err(|e| crate::errors::input_err(format!("eri: {e}")))
    })
}

/// The kwargs `{prefix}stability_max_iter` / `{prefix}stability_max_subspace`
/// (the CLI's `stability_max_*` keys): `ValueError` out of range, or when
/// `runs` is false and no stability eigensolve would read them.
pub(crate) fn stability_limits(
    prefix: &str,
    runs: bool,
    max_iter: Option<usize>,
    max_subspace: Option<usize>,
) -> PyResult<ferric_scf::stability::StabilityLimits> {
    if !runs && (max_iter.is_some() || max_subspace.is_some()) {
        return Err(crate::errors::input_err(format!(
            "{prefix}stability_max_iter and {prefix}stability_max_subspace limit a stability \
             eigensolve that this call does not run; leave them out or turn the check on"
        )));
    }
    ferric_scf::stability::StabilityLimits::from_keys(max_iter, max_subspace)
        .map_err(|e| crate::errors::input_err(format!("{prefix}{e}")))
}

/// Strict parse of a `gc_rotation` kwarg (exactly `"auto"`, `"rot1"` or
/// `"off"`, as `[scf] gc_rotation`); `None` leaves `RhfConfig::gc_rotation` unset
/// (`FERRIC_GC_ROTATE`, then `"auto"`), the library default.
pub(crate) fn parse_gc_rotation(
    s: Option<&str>,
) -> PyResult<Option<ferric_scf::direct_jk::GcRotate>> {
    s.map(ferric_scf::direct_jk::GcRotate::parse_str)
        .transpose()
        .map_err(|e| crate::errors::input_err(format!("gc_rotation: {e}")))
}

/// Check a `ri_k_local` kwarg (a tolerance in Hartree in `(0, 1e-2]`, as
/// `[scf] ri_k_local`); `None` leaves `RhfConfig::ri_k_local` unset
/// (`FERRIC_RI_K_LOCAL`, then off), the library default.
pub(crate) fn parse_ri_k_local(tol: Option<f64>) -> PyResult<Option<f64>> {
    tol.map(ferric_scf::df_pair::local::check_tol)
        .transpose()
        .map_err(crate::errors::input_err)
}

/// Check a `ri_k_local_aux` kwarg (as `[scf] ri_k_local_aux`) beside its
/// `ri_k_local`; `None` leaves it to `FERRIC_RI_K_LOCAL_AUX`, then off. `true`
/// without a tolerance, here or in `FERRIC_RI_K_LOCAL`, is an error.
pub(crate) fn parse_ri_k_local_aux(on: Option<bool>, tol: Option<f64>) -> PyResult<Option<bool>> {
    if on == Some(true) {
        ferric_scf::df_k_nearby::resolve_nearby_tol(on, tol)
            .map_err(|e| crate::errors::input_err(format!("ri_k_local_aux: {e}")))?;
    }
    Ok(on)
}

/// Strict parse of a `gc_kernel` kwarg (exactly `"auto"` or `"off"`, as
/// `[scf] gc_kernel`); `None` leaves `RhfConfig::gc_kernel` unset
/// (`FERRIC_GC_KERNEL`, then `"off"`), the library default.
pub(crate) fn parse_gc_kernel(
    s: Option<&str>,
) -> PyResult<Option<ferric_scf::direct_jk::GcKernel>> {
    s.map(ferric_scf::direct_jk::GcKernel::parse_str)
        .transpose()
        .map_err(|e| crate::errors::input_err(format!("gc_kernel: {e}")))
}

/// Strict parse of a `relativistic` kwarg (`"x2c1e"`); `None` is the
/// nonrelativistic Hamiltonian.
pub(crate) fn parse_relativistic(
    s: Option<&str>,
) -> PyResult<Option<ferric_scf::x2c::Relativistic>> {
    s.map(ferric_scf::x2c::Relativistic::parse_config_str)
        .transpose()
        .map_err(crate::errors::input_err)
}

/// Closed-shell Restricted Hartree-Fock.
///
///     relativistic="x2c1e" (default None, nonrelativistic) replaces T + V by the
///     spin-free X2C-1e core Hamiltonian (PySCF sfx2c1e(); decoupled in the
///     uncontracted basis, c = 137.036). Same kwarg on run_uhf, run_rohf,
///     run_dft/run_ksdft, run_uks and run_roks. Energies only: with_gradient=True,
///     run_optimize(scf_relativistic=) and run_frequencies(scf_relativistic=)
///     raise, as does an ECP atom. Two-electron and property operators stay
///     nonrelativistic; the certificate records "x2c1e" and is Ungraded.
///
///     gc_rotation="auto" | "rot1" | "off" (default None: FERRIC_GC_ROTATE, then
///     "auto"; the CLI's [scf] gc_rotation) chooses the internal contraction
///     rotation of generally contracted bases (cc-pVXZ, ANO) in the exact
///     four-centre J/K builds: the SCF, its in-core ERI store, the Newton,
///     stability and response builds on the same geometry, and with
///     with_gradient=True the gradient's four-centre derivative integrals.
///     "auto" runs both stages, "rot1" the first only, "off" the unrotated
///     builds bit for bit; the spelling is exact (lowercase).
///     It changes energies at the screening-noise level (~1e-11 Ha), never the
///     AO basis; a basis with nothing to rotate (def2, Pople, STO-3G) is
///     unaffected. Same kwarg on run_uhf, run_rohf, run_dft, run_uks and
///     run_roks (not run_ksdft); any other value raises ValueError.
///
///     gc_kernel="auto" | "off" (default None: FERRIC_GC_KERNEL, then "auto"; the
///     CLI's [scf] gc_kernel) lets the rotated direct J/K walk take its (ss|ss)
///     and (ss|sp) quartets from a shared-primitive kernel: each group of
///     columns sharing primitives is evaluated once per group quartet from one
///     pass over the union primitives instead of one libint call per column
///     quartet. It runs only where the rotation is active (gc_rotation not
///     "off", a generally contracted basis) with the pair J/K digest, in the
///     SCF's closed- and open-shell direct builds; "off" is the libint walk bit
///     for bit. Energies move by about 1e-12 Ha. Same kwarg on run_uhf,
///     run_rohf, run_dft, run_uks and run_roks; any other value raises
///     ValueError.
///
///     ri_k_local=None | float (default None: FERRIC_RI_K_LOCAL, then off; the
///     CLI's [scf] ri_k_local) turns on local RI-K with that tolerance in
///     Hartree, in (0, 1e-2]: the pair-major RI-K (HF, global and
///     range-separated hybrids; the last on one MPI rank) builds K from the
///     pivoted Cholesky factor of the density, and each build holds a
///     rigorous bound of ri_k_local on its exchange-energy error, else runs the
///     dense K. With it and the variable unset, K is the dense route's bit for
///     bit. No effect without RI-K. Same kwarg on
///     run_uhf, run_rohf, run_dft, run_uks and run_roks; a value outside the
///     range raises ValueError.
///
///     ri_k_local_aux=True (default None: FERRIC_RI_K_LOCAL_AUX, then off; the
///     CLI's [scf] ri_k_local_aux), with ri_k_local set, also fits each group of
///     density vectors with nearby auxiliary functions only, on molecules
///     extended enough for it to pay. Half of ri_k_local then bounds the
///     truncation of the density and half is held against a measured estimate of
///     the fit's loss, not a proven bound. Same kwarg on run_uhf, run_rohf,
///     run_dft, run_uks, run_roks and run_ksdft; True without a tolerance raises
///     ValueError. Gradients use the global fit.
///
///     with_gradient=True (default False) also returns the analytic nuclear
///     gradient of the reported energy in result.gradient() (natoms x 3,
///     Hartree/Bohr). It differentiates the SCF the run built: exact or
///     density-fitted J/K, COSX exchange (the final-grid pass is dropped, so
///     energy and gradient share the SCF grid), point charges / smeared charges
///     / external field and IEF-PCM solvent. A gradient run is a geometry task:
///     an unset ri_j_precision is "f64" (an explicit one is kept), so pass
///     ri_j_precision="f64" to energy-only runs that must lie on the same
///     surface (finite differences, line searches). An unconverged SCF raises
///     RuntimeError. ValueError before the SCF: symmetry=True / irrep_nelec,
///     a fock_hook without fock_hook_grad, smearing_sigma, mom_after_iter, and
///     the COSX setups the gradient cannot differentiate. Ghost atoms raise
///     RuntimeError.
///
///     fock_hook_grad=grad (with fock_hook and with_gradient=True; otherwise
///     ValueError): grad(D, mol) returns the hook's EXPLICIT nuclear derivative
///     dE_hook/dR at fixed AO density D (the converged total density), shape
///     (natoms, 3), Hartree/Bohr; mol is the Molecule being differentiated. The
///     gradient is the analytic gradient of the hooked SCF plus this term. The
///     hook's Pulay term is already in it (the energy-weighted density comes
///     from the hooked orbitals), so grad must NOT include it, nor any change of
///     D with geometry. It MUST include every dependence of E_hook on the atom
///     positions at fixed D: integrals over AOs centred on the atoms (for
///     V = lam * hcore, lam * AoIntegrals.grad_hcore(D)), operator centres on
///     atoms, classical terms. A hook that depends on D only has grad = zeros.
///     Derivation: `book/src/07-hartree-fock/06-fock-hooks.md#fock-hooks-equations`.
///
///     symmetry=True (default False; False is byte-identical to before): detect
///     the highest Abelian point group, symmetrize and reorient the geometry, and
///     block the Fock diagonalization by irrep. Returns a SymmetricRhfResult (NOT
///     an RhfResult) whose energy belongs to the SYMMETRIZED geometry (shift in
///     max_symmetrization_shift, <= 1e-4 Bohr) and which has no density/MO
///     matrices (they would be in the rotated frame; those accessors raise
///     NotImplementedError). irrep_nelec={"A1": 4, "B2": 2}: pin electrons per
///     irrep (even counts; requires symmetry=True, else ValueError). Closed-shell
///     HF only: solvent, point_charges/external_field/smeared_charges, cosx,
///     stability_descent, soscf, aurora/trah_trigger and the like raise ValueError.
///     The blocked SCF is one plain solve: no convergence-ladder escalation.
///
///     fock_hook=hook adds one density-dependent term: hook(D) is called with the
///     TOTAL density every iteration and returns (E, V); V is added to the Fock
///     matrix and E to the energy (outside the 1/2 Tr[D(h+F)] trace, like E_xc),
///     so the result is variational when V = dE/dD. An exception raised by the
///     hook propagates unchanged. soscf, stability_descent, symmetry, aurora and
///     trah_trigger raise ValueError with a hook (their Hessians or blocked solve
///     do not see it). V must be symmetric to round-off: max |V - V^T| at most
///     4 n eps ||V||_F (n = nao); the driver then uses (V + V^T)/2. A larger
///     asymmetry raises ValueError. Round-off in E grows with ||V||: an
///     energy_conv below it does not converge (site/src/using/python.md,
///     "Fock hooks and starting densities").
///
///     dm0: starting density, the total closed-shell AO density (nao, nao) of
///     this molecule (for example a previous run's ``density()``). The first Fock
///     matrix is built from it. It must be finite, symmetric within the bound
///     above and hold the system's electrons: |tr(D S) - N| at most
///     n^2 eps sum|D_ij S_ij|; otherwise ValueError. Combining it with guess or
///     guess_basis raises ValueError.
///
///     SCF controls (defaults): max_iter 200 (the iteration cap, the Rust RhfConfig default; reaching it returns
///     converged=False and emits a RuntimeWarning naming the unmet criteria),
///     density_conv 1e-6 (RMS density change; the max element is gated at 10x this),
///     energy_conv 1e-3 (|dE| per iteration, a loose sanity bound; a user-set value
///     below the estimated noise floor of dE for the system emits one RuntimeWarning
///     before the SCF starts and changes nothing else), diis_size 8.
///     The result's exit_reason / final_dp_rms / final_dp_max / final_de /
///     unmet_criteria / convergence_summary say where the SCF stopped.
///
///     cosx_grid / cosx_final_pass / cosx_final_grid / cosx_overlap_fit: COSX
///     knobs, read only with ``k_builder="cosx"`` (any of them with another
///     ``k_builder`` raises ValueError). A grid is ``(radial, angular)`` or
///     ``(radial, angular, prune)`` with prune ``"none"`` / ``"sgx"`` /
///     ``"nwchem"``. The default is the pruned sgx (35, 194) SCF grid plus one
///     final pass on the sgx (50, 434) grid.
///     stability_descent: when True, check internal (singlet) stability and, at a
///     saddle of the orbital Hessian, follow the downhill eigenvector and
///     re-converge, keeping the lowest state. Default False.
///
///     stability_max_iter / stability_max_subspace: iterations (default 100) and
///     vectors held (default 40, at least 4) of that check's eigensolve. One that
///     reaches them without confirming its lowest eigenvalue goes on once with
///     twice the iterations and, if the memory budget holds it, twice the
///     subspace; only then is the check INDETERMINATE. ValueError without
///     stability_descent=True.
///
///     df_j_aux / df_k_aux: an aux basis name selects RI-J / RI-K; "" / "exact" /
///     "none" / "off" / "conventional" select conventional four-centre integrals
///     (the same spellings run_dft accepts, also for run_uhf / run_rohf).
///
///     ri_j_precision: storage of the RI-J three-index tensor, "f32" (the default:
///     half the memory, f64 accumulation) or "f64" (bit-identical to the default
///     before 2026-11-07); any other value raises ValueError, and it is ignored
///     without RI-J. The same setting is ``ri_j_precision`` on run_uhf / run_rohf /
///     run_dft / run_ksdft / run_qmmm and ``scf_ri_j_precision`` on drivers with
///     more than one iterative stage (run_cdft, run_frequencies, the MP2 family,
///     GW, TDDFT, ...). Gradients, Hessians, optimisation and frequencies follow
///     the SCF's value; ``result.ri_j_precision`` and the certificate's ``ri-j``
///     entry say what was used and why. The geometry and frequency drivers
///     (run_optimize, run_optimize_uhf, run_optimize_qmmm, run_frequencies,
///     run_saddle, run_irc) default to "f64" instead (the f32 energy surface
///     jitters between nearby geometries); an explicit "f32" is honoured there.
///
///     ri_k_precision: storage of the RI-K (DF-K) V^{-1/2}-dressed three-index
///     tensor, "f64" (default) or "f32" (strict). Both hold
///     the packed lower triangle and contract K in f64; "f64" gives K bit-for-bit
///     the former square f64 tensor, "f32" rounds each stored element once (a
///     quarter of the square tensor's memory). Also accepted by run_uhf,
///     run_rohf, run_dft and run_ksdft, and as ``scf_ri_k_precision`` by run_cdft and
///     run_frequencies. Ignored
///     without RI-K.
///
///     solvent: IEF-PCM implicit solvation, as a dielectric constant (> 1.0) or a
///     solvent name (water, dmso, methanol, ethanol, acetone, dichloromethane,
///     thf, chloroform, toluene, hexane). None = vacuum.
///     pcm_lebedev_order: tesserae per atomic sphere (a Lebedev order with
///         positive weights: any `grid_angular` order except 74, 230, 266).
///
///     smeared_charges: list of (q, x, y, z, width) Gaussian-smeared classical
///     charges (Bohr / Hartree atomic units).
///
///     guess_basis / guess_projection: Q-Chem-style BASIS2 guess (also on
///     run_uhf, run_rohf, run_dft, run_ksdft). guess_basis names a bundled basis;
///     the same SCF (method, functional, charge, multiplicity, settings) is
///     converged in it first and projected into basis_set as the starting point.
///     guess_projection is "fock" (default; Q-Chem FOPPROJECTION: build the
///     target Fock at the projected density and diagonalise) or "overlap"
///     (OVPROJECTION: S_bb^-1 S_bs C, re-orthonormalised). Unknown names, a
///     projection without a basis, or symmetry=True raise ValueError. A
///     secondary SCF that does not converge does not raise: the target starts
///     from its default guess, a warning is printed, and the report says
///     converged=False. With guess_basis set, guess= ("minao"/"sad"/"hcore")
///     selects the SECONDARY SCF's starting point only. The guess can change
///     which SCF state the target converges to. The result's guess_basis
///     property reports the secondary SCF's iterations, energy and convergence.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set,
    max_iter=None, energy_conv=None, density_conv=None, diis_size=None,
    integral_thresh=None, k_builder=None, df_j_aux=None, df_k_aux=None, ri_k_precision=None,
    level_shift=None, mom_after_iter=None,
    guess=None, diis=None, smearing_sigma=None, soscf=None,
    point_charges=None, external_field=None, smeared_charges=None,
    memory_budget_gb=None, solvent=None, pcm_lebedev_order=None,
    stability_descent=None,
    cosx_grid=None, cosx_final_pass=None, cosx_final_grid=None, cosx_overlap_fit=None,
    aurora=None, trah_trigger=None, symmetry=false, irrep_nelec=None,
    fock_hook=None,
    guess_basis=None, guess_projection=None, ri_j_precision=None, dm0=None,
    with_gradient=false, eri=None, relativistic=None, fock_hook_grad=None,
    gc_rotation=None, gc_kernel=None, df_guess=None, ri_k_local=None, ri_k_local_aux=None,
    stability_max_iter=None, stability_max_subspace=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rhf(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    max_iter: Option<usize>,
    energy_conv: Option<f64>,
    density_conv: Option<f64>,
    diis_size: Option<usize>,
    integral_thresh: Option<f64>,
    k_builder: Option<&str>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    ri_k_precision: Option<&str>,
    level_shift: Option<f64>,
    mom_after_iter: Option<usize>,
    guess: Option<&str>,
    diis: Option<&str>,
    smearing_sigma: Option<f64>,
    soscf: Option<bool>,
    point_charges: Option<Vec<(f64, f64, f64, f64)>>,
    external_field: Option<(f64, f64, f64)>,
    smeared_charges: Option<Vec<(f64, f64, f64, f64, f64)>>,
    memory_budget_gb: Option<f64>,
    solvent: Option<&Bound<'_, PyAny>>,
    pcm_lebedev_order: Option<usize>,
    stability_descent: Option<bool>,
    cosx_grid: Option<&Bound<'_, PyAny>>,
    cosx_final_pass: Option<bool>,
    cosx_final_grid: Option<&Bound<'_, PyAny>>,
    cosx_overlap_fit: Option<bool>,
    aurora: Option<bool>,
    trah_trigger: Option<f64>,
    symmetry: bool,
    irrep_nelec: Option<std::collections::BTreeMap<String, usize>>,
    fock_hook: Option<&Bound<'_, PyAny>>,
    guess_basis: Option<&str>,
    guess_projection: Option<&str>,
    ri_j_precision: Option<&str>,
    dm0: Option<numpy::PyReadonlyArray2<'_, f64>>,
    with_gradient: bool,
    eri: Option<&str>,
    relativistic: Option<&str>,
    fock_hook_grad: Option<&Bound<'_, PyAny>>,
    gc_rotation: Option<&str>,
    gc_kernel: Option<&str>,
    df_guess: Option<bool>,
    ri_k_local: Option<f64>,
    ri_k_local_aux: Option<bool>,
    stability_max_iter: Option<usize>,
    stability_max_subspace: Option<usize>,
) -> PyResult<PyObject> {
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    refuse_dm0_with_guess("run_rhf", dm0.is_some(), guess, guess_basis)?;
    let hook = parse_fock_hook("run_rhf", fock_hook, fock_hook_grad, with_gradient)?;
    let fock_hook = hook.as_ref().map(FockHook::callable);
    let guess_basis = parse_guess_basis(guess_basis, guess_projection)?;
    // The molecule with the basis set's ECP core counts applied (no-op
    // without an ECP basis), so nelec() gives the valence count; the
    // effective nuclear charge is set inside PreparedBasis::new from
    // basis_set.ecps.
    // Checked before the system is prepared (Schwarz bounds): a bad value
    // fails before any integral work.
    let ri_k_local = parse_ri_k_local(ri_k_local)?;
    let ri_k_local_aux = parse_ri_k_local_aux(ri_k_local_aux, ri_k_local)?;
    let sys = prepare(py, mol, basis_set)?;
    let (emol, prep) = (sys.mol(), sys.basis());
    let init_guess_density = blocks::checked_dm0(dm0, prep, emol.nelec() as f64, "run_rhf")?;
    // Parse the string/PyO3 kwargs in the order the pre-`ScfOptions` literal
    // evaluated them, so a call with several bad kwargs raises the same error.
    let cosx = resolve_cosx_kwargs(
        k_builder,
        cosx_grid,
        cosx_final_pass,
        cosx_final_grid,
        cosx_overlap_fit,
    )?;
    let ri_j_precision = parse_ri_j_precision(ri_j_precision)?;
    let ri_k_precision = parse_ri_k_precision(ri_k_precision)?;
    let diis_flavor = parse_diis_flavor(diis)?;
    let use_sad_guess = parse_guess(guess)?;
    let pcm = build_pcm_config(solvent, pcm_lebedev_order)?;
    let eri = parse_eri(eri)?;
    let relativistic = parse_relativistic(relativistic)?;
    let trah_trigger = check_trah_trigger(trah_trigger)?;
    // Defaults come from ferric_scf::options, the lowering the CLI `[scf]`
    // section also goes through.
    // Parsed last of the keywords: an unknown spelling was the solver's
    // refusal before the binding parsed it (same class and text).
    let k_builder = crate::parse_k_builder(k_builder)?;
    let kw = ScfKwargs {
        max_iter,
        energy_conv,
        density_conv,
        diis_size,
        diis_flavor: Some(diis_flavor),
        integral_thresh,
        k_builder,
        cosx: Some(cosx),
        df_j_aux: df_j_aux.map(crate::AuxArg::into_inner),
        df_k_aux: df_k_aux.map(crate::AuxArg::into_inner),
        ri_j_precision,
        ri_k_precision,
        level_shift,
        mom_after_iter,
        smearing_sigma,
        soscf,
        guess: Some(guess_from_use_sad(use_sad_guess)),
        guess_basis,
        init_guess_density,
        external_potential: build_external_potential_with_smeared(
            point_charges,
            smeared_charges,
            external_field,
        ),
        pcm,
        // None = "unset -> auto" (ferric_scf::rhf::resolve_three_index_budget),
        // so an omitted kwarg preserves the previous auto-detect behaviour.
        three_index_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        stability_descent,
        symmetry,
        irrep_nelec: irrep_nelec.map(|m| m.into_iter().collect()),
        eri: Some(eri),
        relativistic,
        aurora,
        trah_trigger,
        df_guess: df_guess.is_some(),
        ..ScfKwargs::default()
    };
    let options = scf_options_from_kwargs(ScfEntryPoint::Rhf, kw)?;
    let mut config = options
        .into_rhf_config(ferric_scf::df_j::RiJTask::Energy)
        .py()?;
    config.gc_rotation = parse_gc_rotation(gc_rotation)?;
    config.stability_limits = stability_limits(
        "",
        stability_descent == Some(true),
        stability_max_iter,
        stability_max_subspace,
    )?;
    config.gc_kernel = parse_gc_kernel(gc_kernel)?;
    config.ri_k_local = ri_k_local;
    config.ri_k_local_aux = ri_k_local_aux;
    if with_gradient {
        config = scf_gradient_config("run_rhf", ScfGradientKind::Rhf, &config, fock_hook)?;
        if hook.as_ref().is_some_and(FockHook::lacks_grad) {
            return refuse_hook_without_grad("run_rhf");
        }
    }
    // Release the GIL for the duration of the SCF. Every argument below is an
    // owned Rust value (`sys` holds a clone of the molecule; `config` is built
    // above), so nothing Python-borrowed crosses the closure boundary.
    //
    // Without this, a second Python thread cannot even ENTER this function
    // until the first call returns, so independent jobs submitted from a
    // ThreadPoolExecutor serialize at the FFI boundary no matter how many
    // cores rayon could use. The compute itself never touches the interpreter.
    NoiseFloorCheck {
        fname: "run_rhf",
        family: SolverFamily::ClosedShell,
        user_set: energy_conv.is_some(),
    }
    .before_scf(py, emol, prep, &config);
    let user_set = energy_conv.is_some();
    // A gradient is taken from the converged solve, so it follows the same
    // plan as the energy; only a hooked solve (gradient or not) blocks it.
    let plan = plan_df_guess(
        "run_rhf",
        df_guess,
        &config,
        sys.mol(),
        hook_blocker(fock_hook.is_some()),
    )?;
    if with_gradient {
        let hooked = hook.as_ref().and_then(|h| {
            h.grad().map(|grad| RhfGradientHook {
                hook: h.callable(),
                grad,
                user_set_energy_conv: user_set,
            })
        });
        let args = RhfGradientArgs {
            sys: &sys,
            config,
            hooked,
            plan,
        };
        let result = solve_rhf_with_gradient(py, args)?;
        return Ok(Py::new(py, result)?.into_any());
    }
    solve_rhf_outcome(py, &sys, config, fock_hook, user_set, plan)
}

/// The DF-guess blocker of a `fock_hook`, for [`plan_df_guess`]: the hooked
/// solvers have no pre-stage. A gradient is no blocker: it is taken from the
/// converged solve, whose fixed point the pre-stage does not move.
pub(crate) fn hook_blocker(fock_hooked: bool) -> Option<&'static str> {
    fock_hooked.then_some("a fock_hook is set")
}

/// Which SCF a `with_gradient=True` run differentiates.
#[derive(Clone, Copy)]
pub(crate) enum ScfGradientKind {
    Rhf,
    Uhf,
    Rohf,
}

/// The SCF config of a `with_gradient=True` run of `who`, or the
/// `ValueError` for a setup whose analytic gradient would not be the
/// derivative of the reported energy. Refused before the SCF: a `fock_hook`
/// whose settings the hooked solve refuses
/// ([`ferric_scf::rhf::validate_fock_hook`]); for RHF, `symmetry=True` /
/// `irrep_nelec` (the result lives in the symmetry frame); and what
/// `preflight_cosx_*` refuses (closed-shell smearing and MOM occupations, a
/// COSX setup the gradient cannot differentiate). A COSX final-grid pass is dropped
/// (`gradient_task_config`), so the energy and gradient share the SCF grid.
pub(crate) fn scf_gradient_config(
    who: &str,
    kind: ScfGradientKind,
    config: &RhfConfig,
    fock_hook: Option<&Bound<'_, PyAny>>,
) -> PyResult<RhfConfig> {
    let refuse = |what: &str| {
        Err(crate::errors::input_err(format!(
            "{who}: with_gradient=True cannot be combined with {what}"
        )))
    };
    if fock_hook.is_some() {
        ferric_scf::rhf::validate_fock_hook(config)
            .map_err(|e| crate::errors::input_err_msg(&e, format!("{who}: {e}")))?;
    }
    if matches!(kind, ScfGradientKind::Rhf) && (config.symmetry || config.irrep_nelec.is_some()) {
        return refuse("symmetry=True / irrep_nelec (the result lives in the symmetry frame)");
    }
    let preflight = match kind {
        ScfGradientKind::Rhf => ferric_scf::gradient::preflight_cosx_restricted(config),
        ScfGradientKind::Uhf => ferric_scf::gradient::preflight_cosx_unrestricted(config),
        ScfGradientKind::Rohf => ferric_scf::gradient::preflight_cosx_restricted_open(config),
    };
    preflight.map_err(|e| crate::errors::input_err_msg(&e, format!("{who}: {e}")))?;
    // A gradient is a geometry task: an unset RI-J precision resolves to f64
    // (the f32 RI-J energy surface is jagged between nearby geometries), an
    // explicit one is kept.
    Ok(ferric_scf::gradient::gradient_task_config(config)
        .into_owned()
        .for_geometry_task())
}

/// The analytic gradient (natoms x 3, Hartree/Bohr) of a converged SCF of
/// `kind`, by the dispatcher that differentiates the J/K, exchange and
/// solvation the SCF used (`restricted_scf_gradient` and its open-shell
/// siblings). An unconverged SCF raises: its gradient is not the derivative
/// of its energy. The molecule, orbital basis (its own
/// [`PreparedBasis::basis_set`]) and bounds are `sys`'s, so the gradient
/// cannot be taken on a different system from the one the SCF was solved on.
pub(crate) fn scf_gradient(
    py: Python<'_>,
    kind: ScfGradientKind,
    sys: &PreparedSystem,
    config: &RhfConfig,
    r: &ScfResult,
) -> PyResult<Array2<f64>> {
    use ferric_scf::gradient::{
        restricted_open_scf_gradient, restricted_scf_gradient, unrestricted_scf_gradient,
    };
    if !r.converged {
        return Err(make_err(ferric_core::FerricError::ScfConvergence {
            iterations: r.iterations,
            last_energy: r.energy,
        }));
    }
    let (mol, prep, op, bounds) = (sys.mol(), sys.basis(), sys.op(), sys.bounds());
    let basis = prep.basis_set();
    py.allow_threads(|| match kind {
        ScfGradientKind::Rhf => restricted_scf_gradient(mol, prep, basis, op, bounds, config, r),
        ScfGradientKind::Uhf => unrestricted_scf_gradient(mol, prep, basis, op, bounds, config, r),
        ScfGradientKind::Rohf => {
            restricted_open_scf_gradient(mol, prep, basis, op, bounds, config, r)
        }
    })
    .map_err(make_err)
}

/// A `fock_hook` with its `fock_hook_grad`, for [`solve_rhf_with_gradient`].
pub(crate) struct RhfGradientHook<'a, 'py> {
    pub(crate) hook: &'a Bound<'py, PyAny>,
    pub(crate) grad: &'a blocks::PyFockHookGrad,
    /// The caller passed `energy_conv=` (for [`NoiseFloorCheck::after_hooked_scf`]).
    pub(crate) user_set_energy_conv: bool,
}

/// What [`solve_rhf_with_gradient`] solves and differentiates. There is no
/// separate orbital basis: the result uses the system's
/// ([`PreparedBasis::basis_set`]), as [`solve_open_shell_entry`] does.
pub(crate) struct RhfGradientArgs<'a, 'py> {
    pub(crate) sys: &'a PreparedSystem,
    pub(crate) config: RhfConfig,
    /// `Some`: the solve is the hooked one and the gradient gains the hook's
    /// explicit term.
    pub(crate) hooked: Option<RhfGradientHook<'a, 'py>>,
    /// The DF-guess decision ([`plan_df_guess`]); a hooked solve never runs it.
    pub(crate) plan: ferric_scf::ladder::DfGuessPlan,
}

/// `run_rhf(with_gradient=True)`: the closed-shell solve (the refusals of
/// [`scf_gradient_config`] already ran) and its analytic gradient.
pub(crate) fn solve_rhf_with_gradient(
    py: Python<'_>,
    args: RhfGradientArgs<'_, '_>,
) -> PyResult<PyRhfResult> {
    let RhfGradientArgs {
        sys,
        config,
        hooked,
        plan,
    } = args;
    let (mol, prep) = (sys.mol(), sys.basis());
    let (r, pre) = match &hooked {
        None => py
            .allow_threads(|| sys.solve_rhf_planned(&config, &plan))
            .map_err(make_err)?,
        Some(h) => {
            let (r, term) = blocks::solve_rhf_hooked(py, sys, &config, h.hook)?;
            NoiseFloorCheck {
                fname: "run_rhf",
                family: SolverFamily::ClosedShell,
                user_set: h.user_set_energy_conv,
            }
            .after_hooked_scf(py, mol, prep, &config, term);
            (r, None)
        }
    };
    let mut g = scf_gradient(py, ScfGradientKind::Rhf, sys, &config, &r)?;
    if let Some(h) = &hooked {
        g = h.grad.add_to(py, g, &r, false, mol)?;
    }
    let basis = prep.basis_set();
    let mut result = PyRhfResult::from_scf(mol, basis, r, config, hooked.is_some());
    result.gradient_data = Some(g);
    result.df_guess_info = Some(DfGuessInfo { plan, pre });
    Ok(result)
}

/// A `fock_hook=` with the `fock_hook_grad=` that goes with it: a gradient
/// term without a hook is not representable (see [`parse_fock_hook`]).
pub(crate) struct FockHook<'a, 'py> {
    /// The hook.
    fock: &'a Bound<'py, PyAny>,
    /// Its explicit nuclear derivative (only with `with_gradient=True`).
    grad: Option<blocks::PyFockHookGrad>,
}

/// The `fock_hook` / `fock_hook_grad` kwargs of `who`, parsed into one
/// optional [`FockHook`]: `fock_hook_grad` needs a `fock_hook` and
/// `with_gradient=True` (otherwise it is never read, which raises).
pub(crate) fn parse_fock_hook<'a, 'py>(
    who: &str,
    fock_hook: Option<&'a Bound<'py, PyAny>>,
    fock_hook_grad: Option<&Bound<'_, PyAny>>,
    with_gradient: bool,
) -> PyResult<Option<FockHook<'a, 'py>>> {
    let grad = parse_fock_hook_grad(who, fock_hook, fock_hook_grad, with_gradient)?;
    Ok(fock_hook.map(|fock| FockHook { fock, grad }))
}

impl<'a, 'py> FockHook<'a, 'py> {
    /// The hook callable.
    pub(crate) fn callable(&self) -> &'a Bound<'py, PyAny> {
        self.fock
    }

    /// Its explicit gradient term, if one was passed.
    pub(crate) fn grad(&self) -> Option<&blocks::PyFockHookGrad> {
        self.grad.as_ref()
    }

    /// No `fock_hook_grad=` (refused with `with_gradient=True`).
    pub(crate) fn lacks_grad(&self) -> bool {
        self.grad.is_none()
    }
}

/// The `fock_hook_grad` half of [`parse_fock_hook`].
fn parse_fock_hook_grad(
    who: &str,
    fock_hook: Option<&Bound<'_, PyAny>>,
    fock_hook_grad: Option<&Bound<'_, PyAny>>,
    with_gradient: bool,
) -> PyResult<Option<blocks::PyFockHookGrad>> {
    let Some(g) = fock_hook_grad else {
        return Ok(None);
    };
    let refuse = |why: &str| {
        Err(crate::errors::input_err(format!(
            "{who}: fock_hook_grad {why}"
        )))
    };
    if fock_hook.is_none() {
        return refuse("needs a fock_hook (it is the explicit derivative of the hook's energy)");
    }
    if !with_gradient {
        return refuse("is read only with with_gradient=True");
    }
    blocks::PyFockHookGrad::new(g).map(Some)
}

/// The `ValueError` for `with_gradient=True` with a `fock_hook` but no
/// `fock_hook_grad`.
pub(crate) fn refuse_hook_without_grad<T>(who: &str) -> PyResult<T> {
    Err(crate::errors::input_err(format!(
        "{who}: with_gradient=True with a fock_hook needs fock_hook_grad=, the hook's explicit \
         nuclear derivative dE_hook/dR at fixed density, shape (natoms, 3) in Hartree/Bohr \
         (zeros when the hook depends on the density only); the analytic gradient supplies \
         every other term"
    )))
}

/// A refusal the library classifies as a bad symmetry request
/// (`ferric_scf::symmetric::is_symmetry_refusal`) is a `ValueError` naming
/// `<who>(symmetry=True)`; anything else is a solver failure (`RuntimeError`).
pub(crate) fn symmetry_err(who: &'static str) -> impl Fn(ferric_core::error::FerricError) -> PyErr {
    move |e| {
        if ferric_scf::symmetric::is_symmetry_refusal(&e) {
            crate::errors::input_err(format!("{who}(symmetry=True): {e}"))
        } else {
            make_err(e)
        }
    }
}

/// Run the point-group-blocked closed-shell solve (`config.symmetry` set) and
/// wrap it as a `SymmetricRhfResult`. `who` names the Python entry point in
/// refusals.
pub(crate) fn solve_symmetric_outcome(
    py: Python<'_>,
    who: &'static str,
    sys: &PreparedSystem,
    config: &RhfConfig,
) -> PyResult<PyObject> {
    let (ctx, mol, prep, op, bounds) = (sys.ctx(), sys.mol(), sys.basis(), sys.op(), sys.bounds());
    let sym = py
        .allow_threads(|| {
            ferric_scf::symmetric::solve_rhf_symmetric(ctx, mol, prep, op, bounds, config)
        })
        .map_err(symmetry_err(who))?;
    warn_rhf_not_converged(py, sym.scf_in_frame(), config);
    Ok(Py::new(py, PySymmetricRhfResult::from_solution(sym))?.into_any())
}

/// Solve and wrap: the plain `RhfResult` path (unchanged), or with
/// `config.symmetry` the blocked solve returned as the distinct frame-aware
/// `SymmetricRhfResult`. A `fock_hook` takes the hooked solve
/// (`blocks::solve_rhf_hooked`), which refuses symmetry itself, and is
/// followed by the hook's noise-floor advisory ([`NoiseFloorCheck::after_hooked_scf`];
/// `user_set_energy_conv` says whether `energy_conv` was passed). The plain
/// path runs behind the DF-guess pre-stage when `plan`
/// ([`plan_df_guess`]) says so.
pub(crate) fn solve_rhf_outcome(
    py: Python<'_>,
    sys: &PreparedSystem,
    config: RhfConfig,
    fock_hook: Option<&Bound<'_, PyAny>>,
    user_set_energy_conv: bool,
    plan: ferric_scf::ladder::DfGuessPlan,
) -> PyResult<PyObject> {
    let (mol, prep) = (sys.mol(), sys.basis());
    if let Some(hook) = fock_hook {
        let (r, term) = blocks::solve_rhf_hooked(py, sys, &config, hook)?;
        NoiseFloorCheck {
            fname: "run_rhf",
            family: SolverFamily::ClosedShell,
            user_set: user_set_energy_conv,
        }
        .after_hooked_scf(py, mol, prep, &config, term);
        let info = DfGuessInfo::without_pre_stage(plan);
        return wrap_rhf_result(py, mol, prep.basis_set(), r, config, true, Some(info));
    }
    if config.irrep_nelec.is_some() && !config.symmetry {
        return Err(crate::errors::input_err(
            "run_rhf: irrep_nelec requires symmetry=True",
        ));
    }
    if config.symmetry {
        return solve_symmetric_outcome(py, "run_rhf", sys, &config);
    }
    let (r, pre) = py
        .allow_threads(|| sys.solve_rhf_planned(&config, &plan))
        .map_err(make_err)?;
    let info = DfGuessInfo { plan, pre };
    wrap_rhf_result(py, mol, prep.basis_set(), r, config, false, Some(info))
}

/// Warn if unconverged and wrap a closed-shell solve on the orbital basis
/// `basis` as an `RhfResult`.
pub(crate) fn wrap_rhf_result(
    py: Python<'_>,
    mol: &Molecule,
    basis: &ferric_core::basis::BasisSet,
    r: ScfResult,
    config: RhfConfig,
    fock_hooked: bool,
    df_guess_info: Option<DfGuessInfo>,
) -> PyResult<PyObject> {
    warn_rhf_not_converged(py, &r, &config);
    let mut result = PyRhfResult::from_scf(mol, basis, r, config, fock_hooked);
    result.df_guess_info = df_guess_info;
    Ok(Py::new(py, result)?.into_any())
}

impl PyRhfResult {
    /// Wrap a closed-shell solve on the orbital basis `basis`, with its
    /// certificate.
    fn from_scf(
        mol: &Molecule,
        basis: &ferric_core::basis::BasisSet,
        r: ScfResult,
        config: RhfConfig,
        fock_hooked: bool,
    ) -> Self {
        let certificate_data = scf_kind_certificate(mol, &r, &config, basis, fock_hooked);
        PyRhfResult {
            energy: r.energy,
            converged: r.converged,
            iterations: r.iterations,
            computed_quartets: r.computed_quartets,
            scf_data: Arc::new(r),
            scf_config: Arc::new(config),
            certificate_data,
            gradient_data: None,
            df_guess_info: None,
        }
    }
}

/// Register the two `run_rhf` result types.
pub(crate) fn add_rhf_result_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRhfResult>()?;
    m.add_class::<PySymmetricRhfResult>()
}

/// Result of `run_rhf(..., symmetry=True)` (point-group-blocked closed-shell
/// RHF) and of `run_dft` / `run_ksdft(..., symmetry=True)` (blocked RKS).
///
/// A distinct type from `RhfResult` on purpose. The SCF ran on the
/// reoriented, SYMMETRIZED geometry, so `energy` belongs to that geometry
/// (it differs from the input geometry's energy by the effect of
/// `max_symmetrization_shift`, at most 1e-4 Bohr) and every AO-basis matrix
/// (density, MO coefficients) would live in a rotated frame. Those accessors
/// raise instead of returning matrices that look like input-frame data, and
/// no function that takes an `RhfResult` (gradients, post-HF, Hirshfeld,
/// properties) accepts this object.
#[pyclass(frozen)]
#[pyo3(name = "SymmetricRhfResult")]
pub(crate) struct PySymmetricRhfResult {
    /// Total SCF energy (Hartree) of the symmetrized geometry.
    #[pyo3(get)]
    pub(crate) energy: f64,
    /// Whether the SCF met both convergence thresholds.
    #[pyo3(get)]
    pub(crate) converged: bool,
    /// Number of SCF iterations run.
    #[pyo3(get)]
    pub(crate) iterations: usize,
    /// Schoenflies symbol of the Abelian group used for blocking ("C1" if none).
    #[pyo3(get)]
    pub(crate) point_group: String,
    /// Irrep label of each MO column ("-" for padded linearly dependent columns).
    #[pyo3(get)]
    pub(crate) orbital_irreps: Vec<String>,
    /// Largest atom displacement (Bohr) made by symmetrizing the input geometry.
    #[pyo3(get)]
    pub(crate) max_symmetrization_shift: f64,
    pub(crate) orbital_energies_data: Vec<f64>,
    pub(crate) irrep_occupations: Vec<(String, usize)>,
    pub(crate) symbols: Vec<String>,
    pub(crate) coords_angstrom: Vec<(f64, f64, f64)>,
    pub(crate) rotation: [[f64; 3]; 3],
    pub(crate) origin_angstrom: [f64; 3],
}

impl PySymmetricRhfResult {
    fn from_solution(sym: ferric_scf::symmetric::SymmetricRhf) -> Self {
        let mol = sym.molecule();
        let (rotation, origin_bohr) = sym.frame_transform();
        let symbols = mol.atoms.iter().map(|a| a.symbol.clone()).collect();
        let coords_angstrom = mol
            .atoms
            .iter()
            .map(|a| {
                (
                    a.x / ANGSTROM_TO_BOHR,
                    a.y / ANGSTROM_TO_BOHR,
                    a.zpos / ANGSTROM_TO_BOHR,
                )
            })
            .collect();
        let energy = sym.energy();
        let point_group = sym.group().to_string();
        let orbital_irreps = sym.orbital_irreps().to_vec();
        let max_symmetrization_shift = sym.max_symmetrization_shift();
        let irrep_occupations = sym.irrep_occupations();
        // The class keeps no `ScfResult` (its AO matrices are in the rotated
        // frame and are never returned), so the orbital energies are its only
        // copy: moved out of the solve, not cloned.
        let scf = sym.into_scf_in_frame();
        PySymmetricRhfResult {
            energy,
            converged: scf.converged,
            iterations: scf.iterations,
            point_group,
            orbital_irreps,
            max_symmetrization_shift,
            orbital_energies_data: scf.eps_alpha,
            irrep_occupations,
            symbols,
            coords_angstrom,
            rotation,
            origin_angstrom: origin_bohr.map(|x| x / ANGSTROM_TO_BOHR),
        }
    }
}

pub(crate) const SYMMETRIC_FRAME_MSG: &str =
    "not available for a symmetry=True result: the AO matrices live in the \
reoriented, symmetrized frame (see frame_transform()), not the input frame. Run with \
symmetry=False for density/MO coefficients/gradients.";

#[pymethods]
impl PySymmetricRhfResult {
    #[doc = alias_doc!(energy)]
    #[getter]
    fn total_energy(&self) -> f64 {
        self.energy
    }
    /// Orbital energies (Hartree) in MO-column order, aligned with
    /// `orbital_irreps`. Occupied columns come first (energy-ordered), then
    /// the virtuals, so with `irrep_nelec` the list need not be globally
    /// ascending. Padded linearly dependent columns carry 1e6.
    fn orbital_energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.orbital_energies_data.clone())
    }
    /// Electrons per irrep of the converged state, `{label: n}` (virtual-only
    /// irreps are listed with 0).
    fn irrep_occupations(&self) -> std::collections::BTreeMap<String, usize> {
        self.irrep_occupations.iter().cloned().collect()
    }
    /// Element symbols of the symmetrized geometry, in input atom order.
    fn symbols(&self) -> Vec<String> {
        self.symbols.clone()
    }
    /// The symmetrized, reoriented geometry the energy belongs to (Angstrom,
    /// the symmetry frame), in input atom order.
    fn symmetrized_coords(&self) -> Vec<(f64, f64, f64)> {
        self.coords_angstrom.clone()
    }
    /// `(R, origin)` with `r_sym = R @ (r_in - origin)`; `origin` is an
    /// input-frame point in Angstrom (same units as `Molecule.coords()` and
    /// `symmetrized_coords()`). Identity and zero for C1. The relation holds
    /// to the symmetrization shift (`max_symmetrization_shift`).
    fn frame_transform(&self) -> ([[f64; 3]; 3], [f64; 3]) {
        (self.rotation, self.origin_angstrom)
    }
    /// Unavailable: the density is in the symmetry frame.
    fn density(&self) -> PyResult<()> {
        Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "density(): {SYMMETRIC_FRAME_MSG}"
        )))
    }
    /// Unavailable: the MO coefficients are in the symmetry frame.
    fn mo_coefficients(&self) -> PyResult<()> {
        Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "mo_coefficients(): {SYMMETRIC_FRAME_MSG}"
        )))
    }
    /// Unavailable: no gradient is defined in the symmetry frame.
    fn gradient(&self) -> PyResult<()> {
        Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "gradient(): {SYMMETRIC_FRAME_MSG}"
        )))
    }
}

// ── UHF (open-shell) ──

#[pyclass(frozen)]
#[pyo3(name = "UhfResult")]
pub(crate) struct PyUhfResult {
    #[pyo3(get)]
    pub(crate) energy: f64,
    #[pyo3(get)]
    pub(crate) converged: bool,
    #[pyo3(get)]
    pub(crate) iterations: usize,
    #[pyo3(get)]
    pub(crate) computed_quartets: usize,
    pub(crate) density_alpha_data: Array2<f64>,
    pub(crate) density_beta_data: Array2<f64>,
    pub(crate) eps_alpha_data: Vec<f64>,
    pub(crate) eps_beta_data: Vec<f64>,
    pub(crate) mos_alpha_data: Array2<f64>,
    pub(crate) mos_beta_data: Array2<f64>,
    pub(crate) occ_alpha_data: Vec<f64>,
    pub(crate) occ_beta_data: Vec<f64>,
    pub(crate) cosx_final: Option<ferric_scf::cosx_k::CosxFinalPass>,
    pub(crate) guess_basis_report: Option<ferric_scf::basis2::GuessBasisReport>,
    pub(crate) precision: ferric_core::gpu::provenance::PrecisionRecord,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
    pub(crate) one_step_energy_drop_data: Option<f64>,
    pub(crate) stationarity_tol_data: Option<f64>,
    /// `dE/dR` (natoms x 3, Hartree/Bohr) when solved with `with_gradient=True`.
    pub(crate) gradient_data: Option<Array2<f64>>,
}

/// Occupation number of each MO column of `c` in the spin density `d`:
/// `diag(Cᵀ S D S C)`. With `Cᵀ S C = 1` this recovers `n` from
/// `D = C diag(n) Cᵀ` whatever produced the occupation (aufbau, MOM).
pub(crate) fn mo_occupations(s: &Array2<f64>, c: &Array2<f64>, d: &Array2<f64>) -> Vec<f64> {
    let sc = s.dot(c);
    let dsc = d.dot(&sc);
    (0..c.ncols())
        .map(|k| sc.column(k).dot(&dsc.column(k)))
        .collect()
}

/// The β MO coefficients, orbital energies and density of an open-shell
/// solve. ROHF has one MO set, so its β orbitals and energies are the α ones;
/// the density falls back to the total only when there is no β channel.
pub(crate) fn beta_channel(r: &ScfResult) -> (Array2<f64>, Vec<f64>, Array2<f64>) {
    (
        r.mos_beta.clone().unwrap_or_else(|| r.mos_alpha.clone()),
        r.eps_beta.clone().unwrap_or_else(|| r.eps_alpha.clone()),
        r.density_beta
            .clone()
            .unwrap_or_else(|| r.density_total.clone()),
    )
}

/// The open-shell result both `run_uhf` and `run_rohf` return, with the β
/// channel from [`beta_channel`] and per-spin occupations from
/// [`mo_occupations`].
impl PyUhfResult {
    pub(crate) fn from_scf(
        r: ScfResult,
        mol: &Molecule,
        config: &RhfConfig,
        prep: &PreparedBasis,
        fock_hooked: bool,
    ) -> Self {
        let certificate_data = scf_kind_certificate(mol, &r, config, prep.basis_set(), fock_hooked);
        let s = ferric_integrals::oneelectron::overlap(prep);
        let (mos_beta_data, eps_beta_data, density_beta_data) = beta_channel(&r);
        PyUhfResult {
            occ_alpha_data: mo_occupations(&s, &r.mos_alpha, &r.density_alpha),
            occ_beta_data: mo_occupations(&s, &mos_beta_data, &density_beta_data),
            mos_alpha_data: r.mos_alpha.clone(),
            mos_beta_data,
            one_step_energy_drop_data: r.convergence.and_then(|c| c.one_step_energy_drop),
            stationarity_tol_data: scf_stationarity_tol(&r),
            certificate_data,
            energy: r.energy,
            converged: r.converged,
            iterations: r.iterations,
            computed_quartets: r.computed_quartets,
            density_beta_data,
            density_alpha_data: r.density_alpha,
            cosx_final: r.cosx_final,
            guess_basis_report: r.guess_basis,
            precision: r.precision,
            eps_alpha_data: r.eps_alpha,
            eps_beta_data,
            gradient_data: None,
        }
    }
}

stored_method_result!(PyUhfResult, total_energy: energy, certificate: certificate_data);

#[pymethods]
impl PyUhfResult {
    /// Molecular orbitals the SCF kept. Below the number of basis functions
    /// when the basis is nearly linearly dependent; the MO columns after
    /// these are zero and carry the placeholder energy 1e6.
    #[getter]
    fn n_retained(&self) -> PyResult<usize> {
        retained_and_dropped(&self.mos_alpha_data).map(|(kept, _)| kept)
    }
    /// Basis functions the SCF dropped as linearly dependent: 0 for a
    /// well-conditioned basis. When it is not 0 the certificate's `lindep`
    /// entry gives the cutoff and the smallest overlap eigenvalue kept.
    #[getter]
    fn n_dropped(&self) -> PyResult<usize> {
        retained_and_dropped(&self.mos_alpha_data).map(|(_, dropped)| dropped)
    }
    #[doc = alias_doc!(energy)]
    #[getter]
    fn total_energy(&self) -> f64 {
        crate::method_result::total_energy_getter(self)
    }
    /// Validation certificate of this result (see `RhfResult.certificate`).
    /// A UHF/UKS result solved without `stability_descent=True` carries the
    /// "internal stability not checked" warning.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::method_result::certificate_getter(py, self)
    }
    /// The COSX final-grid pass record (see `RhfResult.cosx_final_pass`).
    #[getter]
    fn cosx_final_pass(&self, py: Python<'_>) -> PyResult<Option<Py<pyo3::types::PyDict>>> {
        cosx_final_dict(py, self.cosx_final)
    }
    /// The secondary-basis guess (`guess_basis=`): `{"basis", "projection",
    /// "iterations", "energy", "nbasis_guess", "nbasis_target", "converged",
    /// "unconverged_reason", "used_as_guess"}` describing the secondary SCF,
    /// or `None` when no secondary-basis guess ran.
    #[getter]
    fn guess_basis(&self, py: Python<'_>) -> PyResult<Option<Py<pyo3::types::PyDict>>> {
        guess_basis_dict(py, self.guess_basis_report.as_ref())
    }
    /// Precision provenance of this SCF (see `RhfResult.precision`).
    #[getter]
    fn precision(&self, py: Python<'_>) -> PyResult<PyObject> {
        precision_dict(py, &self.precision)
    }
    /// First-order energy change of one plain Roothaan step from the converged
    /// density, summed over spins (see `RhfResult.one_step_energy_drop`), or
    /// `None` when the exit is not an aufbau convergence.
    #[getter]
    fn one_step_energy_drop(&self) -> Option<f64> {
        self.one_step_energy_drop_data
    }
    /// The tolerance `one_step_energy_drop` is judged against (see
    /// `RhfResult.stationarity_tol`; the span is the wider of the two spins).
    #[getter]
    fn stationarity_tol(&self) -> Option<f64> {
        self.stationarity_tol_data
    }
    /// Analytic nuclear gradient `dE/dR` as an (natoms, 3) array in
    /// Hartree/Bohr, rows in the Molecule's atom order; `None` unless the
    /// result came from `run_uhf` / `run_rohf(..., with_gradient=True)`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.gradient_data
            .as_ref()
            .map(|g| PyArray2::from_array(py, g))
    }
    fn density_alpha<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.density_alpha_data)
    }
    fn density_beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.density_beta_data)
    }
    fn orbital_energies_alpha<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.eps_alpha_data.clone())
    }
    fn orbital_energies_beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.eps_beta_data.clone())
    }
    /// α MO coefficients (n_bf x n_mo), column k = α MO k: occupied, then
    /// virtual, each block in ascending energy.
    fn mo_coefficients_alpha<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.mos_alpha_data)
    }
    /// β MO coefficients (n_bf x n_mo); the α matrix for ROHF (one MO set).
    fn mo_coefficients_beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.mos_beta_data)
    }
    /// α occupation of each α MO column, `diag(Cᵀ S D_α S C)`.
    fn occupations_alpha<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.occ_alpha_data.clone())
    }
    /// β occupation of each β MO column, `diag(Cᵀ S D_β S C)`.
    fn occupations_beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.occ_beta_data.clone())
    }
    fn __repr__(&self) -> String {
        format!(
            "UhfResult(energy={:.10}, converged={})",
            self.energy, self.converged
        )
    }
    fn __str__(&self) -> String {
        format!(
            "UHF Energy: {:.10} Ha (converged: {}, {} iterations)",
            self.energy, self.converged, self.iterations
        )
    }
}

/// Unrestricted Hartree-Fock (open-shell). α/β electron counts come from the
/// molecule's `charge` and `multiplicity` (set via `Molecule.from_xyz_string`).
/// Exposes the same SCF knob set as `run_rhf`; the convergence aids `level_shift`
/// and `mom_after_iter` are especially useful for open-shell doublets / radicals
/// where DIIS plateaus or the occupied set flip-flops.
///
///   mom_reference     "previous" (default): MOM, when `mom_after_iter` > 0
///                     arms it, compares against the previous iteration's
///                     occupied set. "initial": compare against the STARTING
///                     occupied orbitals (those of `dm0`, or of the guess),
///                     fixed, from the first iteration: PySCF's
///                     `scf.addons.mom_occ`. Holds a non-aufbau start such as
///                     a core hole. Refused with `mom_after_iter` > 0 or
///                     `stability_descent`.
///   guess             "minao" (default; "sad" is an alias) or "hcore". The
///                     bare hcore guess is an explicit opt-in: on some open
///                     shells (e.g. O2/STO-3G) it converges to a different
///                     stationary point. An unrecognised value is an error,
///                     never a silent fallback.
///   stability_descent False (default). When True, check the converged UHF
///                     solution's internal stability and, if it is a SADDLE of
///                     the orbital Hessian, follow the downhill eigenvector and
///                     re-converge, keeping the lowest state
///                     (`RhfConfig::check_stability` + `scf_stability_descent`).
///                     Costs one Davidson eigensolve per solve plus one SCF per
///                     descent taken. Needed where the default guess lands on a
///                     saddle: O2 triplet/STO-3G (1.33 mHa above the UHF
///                     minimum, exactly as PySCF's own default guess does) and
///                     N2+/6-31G. Before this kwarg the repair was unreachable
///                     from Python.
///   stability_max_iter, stability_max_subspace
///                     The limits of that eigensolve, as in `run_rhf`.
///   trah_trigger    None (default) = off. A positive DIIS-error threshold turns
///                   on the trust-region augmented-Hessian (TRAH) solver once the
///                   DIIS error drops below it. A convergence RESCUE: it wins
///                   iterations but costs wall time. Same as the CLI
///                   `[scf] trah_trigger`.
///   soscf, smeared_charges, solvent, pcm_lebedev_order
///                   As for `run_rhf` (`solve_uhf` honours them; a gradient
///                   includes the smeared-charge and IEF-PCM terms).
///
/// Not offered, because `solve_uhf` cannot honour them
/// (`ferric_scf::options::entry::ScfEntryPoint::refused`): `diis`,
/// `smearing_sigma`, `aurora` (closed-shell solver only) and `symmetry` (the
/// blocked open-shell solve has no Python result type yet).
///
/// Note: the exit report (final_* residuals, unmet_criteria, non-convergence RuntimeWarning) is RHF-only today; non-convergence raises.
/// A user-set energy_conv below the estimated (rounding-level) noise floor of dE emits one RuntimeWarning before the SCF starts.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set,
    max_iter=None, energy_conv=None, density_conv=None, diis_size=None,
    integral_thresh=None, k_builder=None, df_j_aux=None, df_k_aux=None, ri_k_precision=None,
    level_shift=None, mom_after_iter=None,
    point_charges=None, external_field=None, memory_budget_gb=None,
    guess=None, stability_descent=None,
    cosx_grid=None, cosx_final_pass=None, cosx_final_grid=None, cosx_overlap_fit=None,
    trah_trigger=None, fock_hook=None, guess_basis=None, guess_projection=None, ri_j_precision=None,
    dm0=None, with_gradient=false, mom_reference=None, eri=None, relativistic=None,
    fock_hook_grad=None,
    soscf=None, smeared_charges=None, solvent=None, pcm_lebedev_order=None,
    gc_rotation=None, gc_kernel=None, ri_k_local=None, ri_k_local_aux=None,
    stability_max_iter=None, stability_max_subspace=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_uhf(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    max_iter: Option<usize>,
    energy_conv: Option<f64>,
    density_conv: Option<f64>,
    diis_size: Option<usize>,
    integral_thresh: Option<f64>,
    k_builder: Option<&str>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    ri_k_precision: Option<&str>,
    level_shift: Option<f64>,
    mom_after_iter: Option<usize>,
    point_charges: Option<Vec<(f64, f64, f64, f64)>>,
    external_field: Option<(f64, f64, f64)>,
    memory_budget_gb: Option<f64>,
    guess: Option<&str>,
    stability_descent: Option<bool>,
    cosx_grid: Option<&Bound<'_, PyAny>>,
    cosx_final_pass: Option<bool>,
    cosx_final_grid: Option<&Bound<'_, PyAny>>,
    cosx_overlap_fit: Option<bool>,
    trah_trigger: Option<f64>,
    fock_hook: Option<&Bound<'_, PyAny>>,
    guess_basis: Option<&str>,
    guess_projection: Option<&str>,
    ri_j_precision: Option<&str>,
    dm0: Option<&Bound<'_, PyAny>>,
    with_gradient: bool,
    mom_reference: Option<&str>,
    eri: Option<&str>,
    relativistic: Option<&str>,
    fock_hook_grad: Option<&Bound<'_, PyAny>>,
    soscf: Option<bool>,
    smeared_charges: Option<Vec<(f64, f64, f64, f64, f64)>>,
    solvent: Option<&Bound<'_, PyAny>>,
    pcm_lebedev_order: Option<usize>,
    gc_rotation: Option<&str>,
    gc_kernel: Option<&str>,
    ri_k_local: Option<f64>,
    ri_k_local_aux: Option<bool>,
    stability_max_iter: Option<usize>,
    stability_max_subspace: Option<usize>,
) -> PyResult<PyUhfResult> {
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    refuse_dm0_with_guess("run_uhf", dm0.is_some(), guess, guess_basis)?;
    let hook = parse_fock_hook("run_uhf", fock_hook, fock_hook_grad, with_gradient)?;
    let mom_reference =
        parse_mom_reference("run_uhf", mom_reference, mom_after_iter, stability_descent)?;
    let trah_trigger = check_trah_trigger(trah_trigger)?;
    let guess_basis = parse_guess_basis(guess_basis, guess_projection)?;
    // The shared strict parser (same as run_rhf and the CLI): a typo must not
    // silently select a different SCF state (on O2/STO-3G the two guesses
    // land on states 0.255 Ha apart).
    let use_sad_guess = parse_guess(guess)?;
    // Checked before the system is prepared (Schwarz bounds): a bad value
    // fails before any integral work.
    let ri_k_local = parse_ri_k_local(ri_k_local)?;
    let ri_k_local_aux = parse_ri_k_local_aux(ri_k_local_aux, ri_k_local)?;
    let sys = prepare(py, mol, basis_set)?;
    let dm0 = match dm0 {
        Some(d) => {
            let n_spin = spin_counts(sys.mol(), "run_uhf")?;
            blocks::checked_dm0_spin(Some(d), sys.basis(), n_spin, "run_uhf")?
        }
        None => None,
    };
    let cosx = resolve_cosx_kwargs(
        k_builder,
        cosx_grid,
        cosx_final_pass,
        cosx_final_grid,
        cosx_overlap_fit,
    )?;
    let ri_j_precision = parse_ri_j_precision(ri_j_precision)?;
    let ri_k_precision = parse_ri_k_precision(ri_k_precision)?;
    let eri = parse_eri(eri)?;
    let relativistic = parse_relativistic(relativistic)?;
    let pcm = build_pcm_config(solvent, pcm_lebedev_order)?;
    // Parsed last of the keywords: an unknown spelling was the solver's
    // refusal before the binding parsed it (same class and text).
    let k_builder = crate::parse_k_builder(k_builder)?;
    let kw = ScfKwargs {
        max_iter,
        energy_conv,
        density_conv,
        diis_size,
        integral_thresh,
        k_builder,
        cosx: Some(cosx),
        df_j_aux: df_j_aux.map(crate::AuxArg::into_inner),
        df_k_aux: df_k_aux.map(crate::AuxArg::into_inner),
        ri_j_precision,
        ri_k_precision,
        level_shift,
        mom_after_iter,
        mom_reference,
        soscf,
        guess: Some(guess_from_use_sad(use_sad_guess)),
        guess_basis,
        external_potential: build_external_potential_with_smeared(
            point_charges,
            smeared_charges,
            external_field,
        ),
        pcm,
        three_index_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        stability_descent,
        eri: Some(eri),
        relativistic,
        trah_trigger,
        ..ScfKwargs::default()
    };
    let options = scf_options_from_kwargs(ScfEntryPoint::Uhf, kw)?;
    let mut config: UhfConfig = options
        .into_rhf_config(ferric_scf::df_j::RiJTask::Energy)
        .py()?;
    config.gc_rotation = parse_gc_rotation(gc_rotation)?;
    config.stability_limits = stability_limits(
        "",
        stability_descent == Some(true),
        stability_max_iter,
        stability_max_subspace,
    )?;
    config.gc_kernel = parse_gc_kernel(gc_kernel)?;
    config.ri_k_local = ri_k_local;
    config.ri_k_local_aux = ri_k_local_aux;
    solve_open_shell_entry(
        py,
        blocks::OpenShell::Uhf,
        OpenShellEntry {
            sys: &sys,
            config,
            hook,
            dm0,
            with_gradient,
            user_set_energy_conv: energy_conv.is_some(),
        },
    )
}

// ── ROHF (open-shell, spin-pure) ──

/// Restricted Open-Shell Hartree-Fock. α/β occupations come from the
/// molecule's `charge` and `multiplicity` (set via `Molecule.from_xyz_string`):
/// `nocc_open = multiplicity - 1` singly-occupied (α) orbitals, the remainder
/// doubly occupied. Coupling is Guest-Saunders (PySCF default; not a knob).
/// Returns the same `UhfResult` shape as `run_uhf` — ROHF's `alpha`/`beta`
/// density and orbital-energy accessors carry the doubly + singly occupied
/// α set and the doubly-occupied-only β set respectively (single set of
/// spin-pure MOs, so `mos_alpha`/`mos_beta` coincide internally but the
/// occupied-orbital semantics differ from UHF). Takes `run_uhf`'s SCF
/// knobs that `solve_rohf` honours (`guess`, `soscf` (the ROHF Newton step),
/// `smeared_charges`, `solvent` / `pcm_lebedev_order` and the `cosx_*` knobs
/// come after `fock_hook_grad`; `solve_rohf` has no COSX final-grid pass, so
/// the default one is skipped and an explicit `cosx_final_pass=True` or
/// `cosx_final_grid` is a `RuntimeError` at the solve), not those it cannot: `stability_descent`
/// (no ROHF stability analysis), `trah_trigger` (no ROHF TRAH step),
/// `mom_reference` (`"initial"` is UHF/UKS only), `diis`, `smearing_sigma`,
/// `aurora` and `symmetry` (see
/// `ferric_scf::options::entry::ScfEntryPoint::refused`).
///
/// Note: the exit report (final_* residuals, unmet_criteria, non-convergence RuntimeWarning) is RHF-only today.
/// A user-set energy_conv below the estimated (rounding-level) noise floor of dE emits one RuntimeWarning before the SCF starts.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set,
    max_iter=None, energy_conv=None, density_conv=None, diis_size=None,
    integral_thresh=None, k_builder=None, df_j_aux=None, df_k_aux=None, ri_k_precision=None,
    level_shift=None, mom_after_iter=None,
    point_charges=None, external_field=None, memory_budget_gb=None, fock_hook=None,
    guess_basis=None, guess_projection=None, ri_j_precision=None, dm0=None,
    with_gradient=false, eri=None, relativistic=None, fock_hook_grad=None,
    guess=None, soscf=None, smeared_charges=None, solvent=None, pcm_lebedev_order=None,
    cosx_grid=None, cosx_final_pass=None, cosx_final_grid=None, cosx_overlap_fit=None,
    gc_rotation=None, gc_kernel=None, ri_k_local=None, ri_k_local_aux=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rohf(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    max_iter: Option<usize>,
    energy_conv: Option<f64>,
    density_conv: Option<f64>,
    diis_size: Option<usize>,
    integral_thresh: Option<f64>,
    k_builder: Option<&str>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    ri_k_precision: Option<&str>,
    level_shift: Option<f64>,
    mom_after_iter: Option<usize>,
    point_charges: Option<Vec<(f64, f64, f64, f64)>>,
    external_field: Option<(f64, f64, f64)>,
    memory_budget_gb: Option<f64>,
    fock_hook: Option<&Bound<'_, PyAny>>,
    guess_basis: Option<&str>,
    guess_projection: Option<&str>,
    ri_j_precision: Option<&str>,
    dm0: Option<&Bound<'_, PyAny>>,
    with_gradient: bool,
    eri: Option<&str>,
    relativistic: Option<&str>,
    fock_hook_grad: Option<&Bound<'_, PyAny>>,
    guess: Option<&str>,
    soscf: Option<bool>,
    smeared_charges: Option<Vec<(f64, f64, f64, f64, f64)>>,
    solvent: Option<&Bound<'_, PyAny>>,
    pcm_lebedev_order: Option<usize>,
    cosx_grid: Option<&Bound<'_, PyAny>>,
    cosx_final_pass: Option<bool>,
    cosx_final_grid: Option<&Bound<'_, PyAny>>,
    cosx_overlap_fit: Option<bool>,
    gc_rotation: Option<&str>,
    gc_kernel: Option<&str>,
    ri_k_local: Option<f64>,
    ri_k_local_aux: Option<bool>,
) -> PyResult<PyUhfResult> {
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    refuse_dm0_with_guess("run_rohf", dm0.is_some(), guess, guess_basis)?;
    let hook = parse_fock_hook("run_rohf", fock_hook, fock_hook_grad, with_gradient)?;
    let guess_basis = parse_guess_basis(guess_basis, guess_projection)?;
    // Checked before the system is prepared (Schwarz bounds): a bad value
    // fails before any integral work.
    let ri_k_local = parse_ri_k_local(ri_k_local)?;
    let ri_k_local_aux = parse_ri_k_local_aux(ri_k_local_aux, ri_k_local)?;
    let sys = prepare(py, mol, basis_set)?;
    let dm0 = match dm0 {
        Some(d) => {
            let n_spin = spin_counts(sys.mol(), "run_rohf")?;
            blocks::checked_dm0_spin(Some(d), sys.basis(), n_spin, "run_rohf")?
        }
        None => None,
    };
    let ri_j_precision = parse_ri_j_precision(ri_j_precision)?;
    let ri_k_precision = parse_ri_k_precision(ri_k_precision)?;
    let eri = parse_eri(eri)?;
    let relativistic = parse_relativistic(relativistic)?;
    let cosx = resolve_cosx_kwargs(
        k_builder,
        cosx_grid,
        cosx_final_pass,
        cosx_final_grid,
        cosx_overlap_fit,
    )?;
    let use_sad_guess = parse_guess(guess)?;
    let pcm = build_pcm_config(solvent, pcm_lebedev_order)?;
    // Parsed last of the keywords: an unknown spelling was the solver's
    // refusal before the binding parsed it (same class and text).
    let k_builder = crate::parse_k_builder(k_builder)?;
    let kw = ScfKwargs {
        max_iter,
        energy_conv,
        density_conv,
        diis_size,
        integral_thresh,
        k_builder,
        cosx: Some(cosx),
        df_j_aux: df_j_aux.map(crate::AuxArg::into_inner),
        df_k_aux: df_k_aux.map(crate::AuxArg::into_inner),
        ri_j_precision,
        ri_k_precision,
        level_shift,
        mom_after_iter,
        soscf,
        guess: Some(guess_from_use_sad(use_sad_guess)),
        guess_basis,
        external_potential: build_external_potential_with_smeared(
            point_charges,
            smeared_charges,
            external_field,
        ),
        pcm,
        three_index_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        eri: Some(eri),
        relativistic,
        ..ScfKwargs::default()
    };
    let options = scf_options_from_kwargs(ScfEntryPoint::Rohf, kw)?;
    let mut config: RohfConfig = options
        .into_rhf_config(ferric_scf::df_j::RiJTask::Energy)
        .py()?;
    config.gc_rotation = parse_gc_rotation(gc_rotation)?;
    config.gc_kernel = parse_gc_kernel(gc_kernel)?;
    config.ri_k_local = ri_k_local;
    config.ri_k_local_aux = ri_k_local_aux;
    solve_open_shell_entry(
        py,
        blocks::OpenShell::Rohf,
        OpenShellEntry {
            sys: &sys,
            config,
            hook,
            dm0,
            with_gradient,
            user_set_energy_conv: energy_conv.is_some(),
        },
    )
}

/// The per-call inputs of [`solve_open_shell_entry`]: the prepared system,
/// the lowered config, the optional [`FockHook`] (with its gradient term), the
/// optional `dm0` and the run switches. There is no separate orbital basis:
/// the gradient uses the system's ([`PreparedBasis::basis_set`]), so the
/// solve and the gradient cannot be handed different bases.
struct OpenShellEntry<'a, 'py> {
    sys: &'a PreparedSystem,
    config: RhfConfig,
    hook: Option<FockHook<'a, 'py>>,
    dm0: Option<(Array2<f64>, Array2<f64>)>,
    /// `with_gradient=True`: also return the analytic nuclear gradient.
    with_gradient: bool,
    /// The caller passed `energy_conv=` (gates the noise-floor warnings).
    user_set_energy_conv: bool,
}

/// The shared tail of `run_uhf` / `run_rohf` once the prepared system and
/// the lowered config are built: the `with_gradient` config and its
/// hook refusal, the noise-floor warnings, the (GIL-released) solve, the
/// optional gradient and the `UhfResult`. `shell` picks the solver, the
/// gradient and the `run_*` name in messages, so they cannot disagree.
fn solve_open_shell_entry(
    py: Python<'_>,
    shell: blocks::OpenShell,
    args: OpenShellEntry<'_, '_>,
) -> PyResult<PyUhfResult> {
    let (who, gradient_kind) = match shell {
        blocks::OpenShell::Uhf => ("run_uhf", ScfGradientKind::Uhf),
        blocks::OpenShell::Rohf => ("run_rohf", ScfGradientKind::Rohf),
    };
    let OpenShellEntry {
        sys,
        mut config,
        hook,
        dm0,
        with_gradient,
        user_set_energy_conv,
    } = args;
    let fock_hook = hook.as_ref().map(FockHook::callable);
    if with_gradient {
        config = scf_gradient_config(who, gradient_kind, &config, fock_hook)?;
        if hook.as_ref().is_some_and(FockHook::lacks_grad) {
            return refuse_hook_without_grad(who);
        }
    }
    let (emol, prep) = (sys.mol(), sys.basis());
    // Release the GIL for the duration of the SCF. Every argument below is an
    // owned Rust value (`sys` holds a clone of the molecule; `config` is built
    // above), so nothing Python-borrowed crosses the closure boundary.
    let floor = NoiseFloorCheck {
        fname: who,
        family: SolverFamily::OpenShell,
        user_set: user_set_energy_conv,
    };
    floor.before_scf(py, emol, prep, &config);
    let fock_hooked = fock_hook.is_some();
    let (r, term) = blocks::solve_open_shell(py, shell, sys, &config, fock_hook, dm0.as_ref())?;
    floor.after_hooked_scf(py, emol, prep, &config, term);
    let gradient = with_gradient
        .then(|| {
            let k = gradient_kind;
            let g = scf_gradient(py, k, sys, &config, &r)?;
            match hook.as_ref().and_then(FockHook::grad) {
                Some(h) => h.add_to(py, g, &r, true, emol),
                None => Ok(g),
            }
        })
        .transpose()?;
    let mut result = PyUhfResult::from_scf(r, emol, &config, prep, fock_hooked);
    result.gradient_data = gradient;
    Ok(result)
}
