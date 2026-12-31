//! RPA bindings: moved verbatim from `lib.rs`.

use super::*;
use crate::frozen_core::FrozenCoreArg;
use crate::pdep_properties::{
    cube_spec, flat3, nd, run_property_bundle, BundleJob, PropertyKwargs,
};
use crate::reference_file::{solve_reference, solve_rhf_reference, with_read_route, ReferenceFile};

// ── RS-MP2-RPA (MP2 + LR rings, or MP2 + LR + mixed rings) ──

/// What one operator contributes to an RS-MP2-RPA point: the RI-MP2
/// correlation energy under it with its opposite-/same-spin parts, the
/// second-order ring term `dmp2`, and the dRPA energy `ring` when it was
/// computed (`rings="all"` computes it for Coulomb, long range and short
/// range). Open shell: `e_os = E_ab`, `e_ss = E_aa + E_bb`, and
/// `e_ss_split = (E_aa, E_bb)`. A range or term the run did not compute is NaN (`ring`:
/// None); the local response of `lr_propagator` leaves the MP2 terms of the long range so.
#[pyclass(frozen, get_all, from_py_object)]
#[pyo3(name = "RangeTerms")]
#[derive(Clone)]
pub(crate) struct PyRangeTerms {
    pub(crate) e_mp2: f64,
    pub(crate) e_os: f64,
    pub(crate) e_ss: f64,
    pub(crate) e_ss_split: Option<(f64, f64)>,
    pub(crate) dmp2: f64,
    pub(crate) ring: Option<f64>,
}

impl From<ferric_rpa::RangeTerms> for PyRangeTerms {
    fn from(t: ferric_rpa::RangeTerms) -> Self {
        Self {
            e_mp2: t.e_mp2,
            e_os: t.e_os,
            e_ss: t.e_ss,
            e_ss_split: t.e_ss_split,
            dmp2: t.dmp2,
            ring: t.ring,
        }
    }
}

#[pymethods]
impl PyRangeTerms {
    fn __repr__(&self) -> String {
        format!(
            "RangeTerms(e_mp2={:.10}, e_os={:.10}, e_ss={:.10}, dmp2={:.10}, ring={:?})",
            self.e_mp2, self.e_os, self.e_ss, self.dmp2, self.ring
        )
    }
}

#[pyclass(frozen)]
#[pyo3(name = "RsMp2RpaResult")]
pub(crate) struct PyRsMp2RpaResult {
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    /// The reference SCF: "RHF" for a singlet, "UHF" for multiplicity > 1
    /// (then `rhf_energy` is the UHF energy and `e_dmp2_lr` is
    /// `E_ab + (D_aa + D_bb)/2`, the second-order term of the U-dRPA).
    #[pyo3(get)]
    pub(crate) reference: String,
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    /// Correlation energy of the formulation, without `e_singles`.
    #[pyo3(get)]
    pub(crate) e_corr: f64,
    /// Second-order singles energy of a ROHF reference, in `total_energy`;
    /// None for RHF and UHF.
    #[pyo3(get)]
    pub(crate) e_singles: Option<f64>,
    /// SR-MP2 + LR-dRPA: E_MP2[erfc] + E_dRPA[erf], a diagnostic that misses the
    /// cross terms of the two ranges. None for `formulation="mixed-rings"`.
    #[pyo3(get)]
    pub(crate) e_corr_split: Option<f64>,
    /// The formulation of `e_corr`: "lr-rings" or "mixed-rings".
    #[pyo3(get)]
    pub(crate) formulation: String,
    #[pyo3(get)]
    pub(crate) e_mp2_full: f64,
    #[pyo3(get)]
    pub(crate) e_sr_mp2: f64,
    /// NaN where the run does not make it (the local response, `lr_propagator`, has the
    /// second-order terms of the ring only).
    #[pyo3(get)]
    pub(crate) e_lr_mp2: f64,
    #[pyo3(get)]
    pub(crate) e_dmp2_lr: f64,
    /// E_dRPA[erf] ("lr-rings" only; None for "mixed-rings").
    #[pyo3(get)]
    pub(crate) e_drpa_lr: Option<f64>,
    /// ΔdRPA[Coulomb] = E_dRPA[Coulomb] − 2·E_OS[Coulomb] ("mixed-rings" only).
    #[pyo3(get)]
    pub(crate) e_delta_drpa_full: Option<f64>,
    /// ΔdRPA[erfc] = E_dRPA[erfc] − 2·E_OS[erfc] ("mixed-rings" only).
    #[pyo3(get)]
    pub(crate) e_delta_drpa_sr: Option<f64>,
    /// The Coulomb operator's terms (MP2, spin parts, dMP2, dRPA if computed).
    #[pyo3(get)]
    pub(crate) full: PyRangeTerms,
    /// The long-range operator's terms (erf, or terf).
    #[pyo3(get)]
    pub(crate) lr: PyRangeTerms,
    /// The short-range operator's terms (erfc, or terfc).
    #[pyo3(get)]
    pub(crate) sr: PyRangeTerms,
    /// How the reference SCF built J/K: "exact", "rijk" or "rijcosx".
    #[pyo3(get)]
    pub(crate) scf_jk: String,
    /// The printout's SCF J/K echo (`ScfJk::label`: names a non-default
    /// exchange builder on the exact path).
    #[pyo3(get)]
    pub(crate) jk_label: String,
    /// The SCF's JK-fitting basis (`None` for "exact").
    #[pyo3(get)]
    pub(crate) jk_auxbasis: Option<String>,
    pub(crate) matched: Option<ferric_rpa::rs_mp2_rpa_matched::MatchedStats>,
    pub(crate) lr_aux: Option<ferric_rpa::LrAuxStats>,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

stored_method_result!(PyRsMp2RpaResult, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyRsMp2RpaResult {
    /// The earlier name of `e_corr_split`.
    #[getter]
    fn e_corr_naive(&self) -> Option<f64> {
        self.e_corr_split
    }
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// None for the exact run. With `local_matched_eps`: a dict with
    /// `subtraction` ("matched"), `eps`, `switch_ratio`, `lambda_boys`,
    /// `pairs`, `pairs_total`, `mean_domain`, `n_vir`, `kept_fraction` and
    /// `iterations`. The MP2 energies of the two ranges and every spin part
    /// are then NaN: that run does not compute them.
    #[getter]
    fn local<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let Some(m) = &self.matched else {
            return Ok(None);
        };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("subtraction", "matched")?;
        d.set_item("eps", m.local.eps)?;
        d.set_item("switch_ratio", m.local.switch_ratio)?;
        d.set_item("lambda_boys", m.local.lambda_boys)?;
        d.set_item("pairs", m.pairs)?;
        d.set_item("pairs_total", m.pairs_total)?;
        d.set_item("mean_domain", m.mean_domain)?;
        d.set_item("n_vir", m.n_vir)?;
        d.set_item("kept_fraction", m.kept_fraction)?;
        d.set_item("iterations", (m.iterations[0], m.iterations[1]))?;
        Ok(Some(d))
    }
    /// None in the full fitting set. With `lr_aux_threshold`: a dict with
    /// `lr_aux_threshold`, `functions` (kept for the long-range numbers) and
    /// `functions_full`.
    #[getter]
    fn long_range_ri<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, pyo3::types::PyDict>>> {
        let Some(s) = &self.lr_aux else {
            return Ok(None);
        };
        let d = pyo3::types::PyDict::new(py);
        d.set_item("lr_aux_threshold", s.threshold)?;
        d.set_item("functions", s.functions)?;
        d.set_item("functions_full", s.functions_full)?;
        Ok(Some(d))
    }
    fn __repr__(&self) -> String {
        format!(
            "RsMp2RpaResult(total_energy={:.10}, e_corr={:.10})",
            self.total_energy, self.e_corr,
        )
    }
    fn __str__(&self) -> String {
        format!(
            "RS-MP2-RPA Total Energy: {:.10} Ha (RHF: {:.10}, corr: {:.10}, SR-MP2: {:.10}, LR-MP2: {:.10}) [SCF J/K: {}]",
            self.total_energy, self.rhf_energy, self.e_corr, self.e_sr_mp2, self.e_lr_mp2,
            self.jk_label,
        )
    }
}

/// SR-MP2 + LR-dRPA on an RHF reference, or a UHF one for multiplicity > 1
/// (spin-summed U-MP2 and U-dRPA) (`formulation` "lr-rings" or
/// "mixed-rings"; `attenuator` "erf" with `omega` in A^-1, "terf" with
/// `r0` in A, or "both": the erf points of `omega`, then the terf points of
/// `r0`, from one SCF and one Coulomb stage). `n_quad`: frequency points of
/// every dRPA (default 20, elliptic rule).
///
/// On ROHF orbitals (`read_reference`) `total_energy` includes `e_singles`.
///
/// `scf_jk` / `jk_auxbasis` work as in `run_rimp2` (default "exact"), except
/// that `jk_auxbasis` alone selects "rijk". A `k_builder` under "rijk" is a ValueError (it used to
/// be ignored with a warning). The mode actually used is echoed as
/// `result.scf_jk` / `result.jk_auxbasis`.
///
/// The analytic gradient of `E_RHF + E_c^RPA` on the run's own converged RHF
/// (full rank, dense, Coulomb: `refuse_pdep_rpa_gradient` has screened the
/// settings), the function behind the CLI's pdep-rpa `task = "optimize"`.
pub(crate) fn pdep_rpa_total_gradient(
    dfbs: &PreparedAux<'_>,
    rhf: &ferric_scf::result::ScfResult,
    cfg: &ferric_rpa::PdepRpaConfig,
) -> Result<Array2<f64>, ferric_core::FerricError> {
    ferric_rpa::gradient_analytic::rpa_analytic_gradient_on(
        dfbs,
        rhf,
        cfg,
        ferric_rpa::gradient_analytic::RingOrder::Full,
    )
    .map(|g| g.gradient)
}

/// What `run_pdep_rpa(with_gradient=True)` must refuse: every setting that
/// makes the reported energy something other than the full-rank dense
/// Coulomb RI-dRPA on an exact closed-shell RHF reference, the one
/// `ferric_rpa::gradient_analytic` differentiates.
pub(crate) struct GradientScope<'a> {
    /// The Python function, for the message.
    pub(crate) who: &'static str,
    pub(crate) multiplicity: usize,
    pub(crate) trunc_thresh: Option<f64>,
    pub(crate) chi0_sparsity: Option<&'a str>,
    pub(crate) chi0_backend: Option<&'a str>,
    pub(crate) k_builder: Option<&'a str>,
    /// `df_j_aux` / `df_k_aux` given (an RI-JK reference).
    pub(crate) df_aux: bool,
    /// Point charges, an external field or a solvent in the reference SCF.
    pub(crate) environment: bool,
    /// A property bundle, an NPZ export or eigenpotential cubes.
    pub(crate) properties: bool,
    pub(crate) run_diagnostics: bool,
}

/// Raise `ValueError` for any setting the analytic RPA gradient does not
/// differentiate, before any integral is computed. The list is
/// `gradient_analytic::check_analytic_scope` (full rank, dense chi0, dense
/// sparsity, Coulomb) plus the reference-SCF settings the gradient does not
/// see (it takes none of the external potential, PCM or COSX terms).
pub(crate) fn refuse_pdep_rpa_gradient(s: &GradientScope<'_>) -> PyResult<()> {
    let refuse = |what: String| {
        Err(crate::errors::input_err(format!(
            "{}: with_gradient=True {what}",
            s.who
        )))
    };
    if s.multiplicity > 1 {
        return refuse(format!(
            "is closed-shell only (there is no open-shell RPA gradient), but the molecule has \
             multiplicity {}",
            s.multiplicity
        ));
    }
    if let Some(t) = s.trunc_thresh {
        if t != 0.0 {
            return refuse(format!(
                "differentiates the full-rank energy, but trunc_thresh={t} truncates the PDEP \
                 basis: omit trunc_thresh (it is 0 with with_gradient) or pass 0"
            ));
        }
    }
    if !matches!(
        ferric_rpa::config::Chi0Sparsity::parse_config_str(s.chi0_sparsity),
        Ok(ferric_rpa::config::Chi0Sparsity::Dense)
    ) {
        return refuse("differentiates dense chi0 only: omit chi0_sparsity".into());
    }
    match ferric_rpa::config::Chi0Backend::parse_config_str(s.chi0_backend) {
        Err(e) => return Err(crate::errors::input_err(e)),
        Ok(ferric_rpa::config::Chi0Backend::Dense) => {}
        _ => return refuse("differentiates the exact energy denominator, not Laplace".into()),
    }
    // The spelling as passed (the SCF config parses it after this check).
    if s.k_builder
        .is_some_and(ferric_scf::options::KBuilderKind::spells_cosx)
    {
        return refuse("has no COSX exchange response: use an exact k_builder or omit it".into());
    }
    if s.df_aux {
        return refuse(
            "differentiates the exact four-centre J/K reference: omit df_j_aux and df_k_aux".into(),
        );
    }
    if s.environment {
        return refuse(
            "does not differentiate the point-charge / field / solvent terms of the reference: \
             remove point_charges, external_field and solvent"
                .into(),
        );
    }
    if s.properties {
        return refuse(
            "returns the gradient only: remove properties, export_npz, compute_* and \
             export_eigpot_*"
                .into(),
        );
    }
    if s.run_diagnostics {
        return refuse("does not run the diagnostics pass: remove run_diagnostics".into());
    }
    Ok(())
}

/// `local_matched_eps`: the local second order of `ferric_rpa::rs_mp2_rpa_matched`
/// (Hartree, 0 keeps everything); off unless given. `local_switch_ratio` is the
/// width of its smooth cutoff, which ends at `local_matched_eps / local_switch_ratio`.
///
/// `lr_aux_threshold`: the long-range numbers of formulation "lr-rings" in the part of
/// the fitting set the long-range interaction needs (`BasisSet.long_range_aux`).
///
/// `lr_local_fit`: `(inner, outer)` in Angstrom; with `lr_aux_threshold`, the occupied
/// coefficients of the long range are fitted locally in the small set, each shell whole
/// within `inner` of the orbital's centre and absent beyond `outer`. Off unless given.
/// `lr_propagator` (`(inner, outer)` in Angstrom, with `lr_local_fit`): the response of the
/// long-range dRPA is made in imaginary time with the occupied propagator faded over the window
/// (8 to 10 Angstrom is the measured choice). The windows, the number of times and the kernel error of
/// the time grid are in `result.certificate`.
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` (`run_uhf` for an open-shell molecule) solves.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, omega=None, frozen_core=None, k_builder=None, formulation=None, attenuator=None, r0=None, terf_omega=None, memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, rings=None, scf_ri_k_local=None, n_quad=None, omega_ang=None, omega_bohr=None, lr_aux_threshold=None, lr_local_fit=None, lr_propagator=None, local_matched_eps=None, local_switch_ratio=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rs_mp2_rpa(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    omega: Option<&Bound<'_, PyAny>>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    formulation: Option<&Bound<'_, PyAny>>,
    attenuator: Option<&str>,
    r0: Option<&Bound<'_, PyAny>>,
    terf_omega: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    scf_jk: Option<&str>,
    jk_auxbasis: Option<&str>,
    scf_ri_j_precision: Option<&str>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    rings: Option<&str>,
    scf_ri_k_local: Option<f64>,
    n_quad: Option<usize>,
    omega_ang: Option<&Bound<'_, PyAny>>,
    omega_bohr: Option<&Bound<'_, PyAny>>,
    lr_aux_threshold: Option<f64>,
    lr_local_fit: Option<(f64, f64)>,
    lr_propagator: Option<(f64, f64)>,
    local_matched_eps: Option<f64>,
    local_switch_ratio: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_rs_mp2_rpa",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    if n_quad == Some(0) {
        return Err(crate::errors::input_err("n_quad must be at least 1"));
    }
    let small_set = [lr_aux_threshold.is_some(), lr_local_fit.is_some()].contains(&true);
    let matched = matched_local(local_matched_eps, local_switch_ratio, mol, rings, small_set)?;
    check_lr_aux_threshold(lr_aux_threshold)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    let rings = ring_selection(rings)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let reference_file = ReferenceFile::new(
        "run_rs_mp2_rpa",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    // `jk_auxbasis` alone has always selected RI-JK here.
    let scf_jk = scf_jk.or(jk_auxbasis.map(|_| "rijk"));
    let (cfg_rhf, jk) = mp2_reference_config(
        "run_rs_mp2_rpa",
        &basis_set.inner.name,
        k_builder,
        memory_budget_gb,
        scf_jk,
        jk_auxbasis,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
        scf_ri_j_precision,
    )?;
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let df_guess = crate::scf::reference_plan("run_rs_mp2_rpa", scf_df_guess, &cfg_rhf, sys.mol())?;
    let (rhf, read_from) = solve_reference(reference_file.as_ref(), &sys, &cfg_rhf, &df_guess)?;
    let mol = sys.mol();
    let (forms, forms_seq) = rs_scan_axis::<String>(formulation, "formulation")?;
    let forms = match forms {
        None => vec![ferric_rpa::RsMp2RpaFormulation::default()],
        Some(names) => names
            .iter()
            .map(|f| ferric_rpa::RsMp2RpaFormulation::parse(f))
            .collect::<Result<Vec<_>, _>>()
            .map_err(crate::errors::input_err)?,
    };
    // attenuator: "erf" (default, ω in Å⁻¹), "terf" (r0 in Å, ω derived), or
    // "both": the erf points of `omega` and the terf points of `r0` in one run,
    // configured as terf.
    let (atten, both) = match attenuator.unwrap_or("erf") {
        "erf" => (ferric_rpa::rs_mp2_rpa::Attenuator::Erf, false),
        "terf" => (ferric_rpa::rs_mp2_rpa::Attenuator::Terf, false),
        "both" => (ferric_rpa::rs_mp2_rpa::Attenuator::Terf, true),
        other => {
            return Err(crate::errors::input_err(format!(
                "unknown attenuator \"{other}\"; expected \"erf\", \"terf\" or \"both\""
            )))
        }
    };
    let terf = matches!(atten, ferric_rpa::rs_mp2_rpa::Attenuator::Terf);
    // The scan axis is `omega` for erf and `terf_omega` for terf; a list on
    // the other one has no meaning and is refused.
    let ang_inv = crate::omega_unit::OmegaUnit::AngstromInverse;
    let picked =
        crate::omega_unit::pick(py, "run_rs_mp2_rpa", ang_inv, omega, omega_ang, omega_bohr)?;
    let (omegas, omega_seq) = rs_scan_axis::<f64>(picked.map(|(o, _)| o), "omega")?;
    // Å⁻¹ from here on, whichever name gave it.
    let to_ang_inv = picked.map_or(1.0, |(_, unit)| unit.factor_to(ang_inv));
    let omegas = omegas.map(|v| v.iter().map(|w| w * to_ang_inv).collect::<Vec<f64>>());
    let (terf_omegas, terf_seq) = rs_scan_axis::<f64>(terf_omega, "terf_omega")?;
    let (r0s, r0_seq) = rs_scan_axis::<f64>(r0, "r0")?;
    if both && (omegas.is_none() || r0s.is_none() || terf_seq) {
        return Err(crate::errors::input_err(
            "attenuator=\"both\" needs omega (the erf points) and r0 (the terf points); \
             terf_omega, if given, is one value",
        ));
    }
    if r0_seq && (!terf || terf_seq) {
        return Err(crate::errors::input_err(
            "a list-valued r0 scans the terf split: it needs attenuator=\"terf\" or \"both\" \
             and a scalar terf_omega or none",
        ));
    }
    if omega_seq && terf && !both {
        return Err(crate::errors::input_err(
            "omega is ignored with attenuator=\"terf\"; scan the seam sharpness with a list-valued terf_omega",
        ));
    }
    if terf_seq && !terf {
        return Err(crate::errors::input_err(
            "terf_omega needs attenuator=\"terf\"; scan an erf split with a list-valued omega",
        ));
    }
    // A scalar on the other attenuator's axis is not used either; refuse it
    // as a list is, instead of returning a number for a split nobody asked for.
    if terf && !both && omegas.is_some() {
        return Err(crate::errors::input_err(
            "omega is not used with attenuator=\"terf\" (r0 sets the split, terf_omega the seam \
             sharpness); drop it, or use attenuator=\"both\" for the erf points as well",
        ));
    }
    if !terf && (r0s.is_some() || terf_omegas.is_some()) {
        return Err(crate::errors::input_err(
            "r0 and terf_omega belong to the terf split: pass attenuator=\"terf\" (or \"both\" \
             with omega), or drop them for the erf split at omega",
        ));
    }
    let is_scan = forms_seq || omega_seq || terf_seq || r0_seq || both;
    refuse_matched(
        &matched,
        is_scan || forms[0] != ferric_rpa::RsMp2RpaFormulation::LrRings,
        "local_matched_eps runs one point of formulation \"lr-rings\": pass scalars",
    )?;
    check_axes([
        ("omega", &omegas),
        ("terf_omega", &terf_omegas),
        ("r0", &r0s),
    ])?;
    refuse_small_set_of_rings(lr_aux_threshold, &forms)?;
    if forms
        .iter()
        .enumerate()
        .any(|(i, f)| forms[..i].contains(f))
    {
        return Err(crate::errors::input_err(
            "formulation lists the same formulation twice",
        ));
    }
    // omega is supplied in Å⁻¹; convert to Bohr⁻¹ for the operator. r0 is
    // supplied in Å and converted to Bohr for RsMp2RpaConfig (Bohr-native).
    const ANG2BOHR_R0: f64 = ANGSTROM_TO_BOHR;
    let to_bohr = ferric_core::units::BOHR_INV_PER_ANG_INV;
    let omega_default = ferric_mp2::attenuated::DEFAULT_OMEGA_PER_ANGSTROM;
    let r0_default = ferric_rpa::rs_mp2_rpa::DEFAULT_R0_BOHR / ANG2BOHR_R0;
    let mut cfg = ferric_rpa::RsMp2RpaConfig {
        omega: omegas.as_ref().map_or(omega_default, |v| v[0]) * to_bohr,
        attenuator: atten,
        r0: r0s.as_ref().map_or(r0_default, |v| v[0]) * ANG2BOHR_R0,
        // terf_omega in Å⁻¹ (same convention as omega); None keeps the
        // Dutoi curvature link ω = 1/(r0·√2). Terf-only.
        terf_omega: terf_omegas.as_ref().map(|v| v[0] * to_bohr),
        frozen_core: frozen_core.unwrap_or(0),
        formulation: forms[0],
        rings,
        lr_aux_threshold,
        lr_local_fit: local_fit(lr_local_fit, lr_propagator)?,
        ..Default::default()
    };
    cfg.drpa.memory_budget_bytes = budget_bytes_from_gb(memory_budget_gb);
    if let Some(n) = n_quad {
        cfg.drpa.quadrature.n_points = n;
    }
    let r0s_bohr: Vec<f64> = r0s.iter().flatten().map(|r| r * ANG2BOHR_R0).collect();
    // The terf points of an r0 scan with their configurations.
    let r0_points = |rs: Vec<ferric_rpa::RsMp2RpaResult>| {
        rs.into_iter()
            .enumerate()
            .map(|(k, r)| {
                let c = ferric_rpa::RsMp2RpaConfig {
                    formulation: forms[k % forms.len()],
                    r0: r0s_bohr[k / forms.len()],
                    ..cfg.clone()
                };
                (c, r)
            })
            .collect::<Vec<_>>()
    };
    // One (config, result) per (point, formulation), point-major.
    let mut points: Vec<(ferric_rpa::RsMp2RpaConfig, ferric_rpa::RsMp2RpaResult)> = Vec::new();
    if both {
        let bohr: Vec<f64> = omegas.iter().flatten().map(|w| w * to_bohr).collect();
        let grid = ferric_rpa::ErfTerfGrid {
            omegas: &bohr,
            r0s: &r0s_bohr,
        };
        let (erf, terf) =
            ferric_rpa::rs_mp2_lr_rpa_erf_terf_scan_on(&dfbs, &rhf, &cfg, grid, &forms)
                .map_err(crate::make_err)?;
        for (k, r) in erf.into_iter().enumerate() {
            let c = ferric_rpa::RsMp2RpaConfig {
                attenuator: ferric_rpa::rs_mp2_rpa::Attenuator::Erf,
                formulation: forms[k % forms.len()],
                omega: bohr[k / forms.len()],
                ..cfg.clone()
            };
            points.push((c, r));
        }
        points.extend(r0_points(terf));
    } else if r0_seq {
        let rs = ferric_rpa::rs_mp2_lr_rpa_r0_scan_on(&dfbs, &rhf, &cfg, &r0s_bohr, &forms)
            .map_err(crate::make_err)?;
        points.extend(r0_points(rs));
    } else if is_scan {
        let axis: Vec<f64> = if terf {
            terf_omegas.clone().ok_or_else(|| {
                crate::errors::input_err(
                    "scanning formulations with attenuator=\"terf\" needs terf_omega",
                )
            })?
        } else {
            omegas.clone().unwrap_or_else(|| vec![omega_default])
        };
        let bohr: Vec<f64> = axis.iter().map(|w| w * to_bohr).collect();
        let rs = ferric_rpa::rs_mp2_lr_rpa_scan_on(&dfbs, &rhf, &cfg, &bohr, &forms)
            .map_err(crate::make_err)?;
        for (k, r) in rs.into_iter().enumerate() {
            let mut c = cfg.clone();
            c.formulation = forms[k % forms.len()];
            if terf {
                c.terf_omega = Some(bohr[k / forms.len()]);
            } else {
                c.omega = bohr[k / forms.len()];
            }
            points.push((c, r));
        }
    } else {
        let r = ferric_rpa::rs_mp2_rpa_matched::rs_mp2_lr_rpa_point_on(
            &dfbs,
            &rhf,
            &cfg,
            matched.as_ref(),
        )
        .map_err(crate::make_err)?;
        points.push((cfg.clone(), r));
    }
    let base_cert = with_read_route(
        reference_certificate(mol, &rhf, &cfg_rhf, &basis_set.inner),
        read_from,
    );
    let mut out = Vec::with_capacity(points.len());
    for (c, r) in points {
        let certificate_data = ferric_rpa::certificate::with_rs_mp2_rpa_result(
            ferric_rpa::certificate::rs_mp2_rpa_certificate(&base_cert, &auxbasis.inner.name, &c),
            &r,
        );
        out.push(PyRsMp2RpaResult {
            total_energy: r.total_energy,
            reference: crate::mp2::reference_name(&rhf),
            rhf_energy: rhf.energy,
            e_corr: r.e_corr,
            e_singles: r.e_singles,
            e_corr_split: r.e_corr_split,
            formulation: c.formulation.name().to_string(),
            e_mp2_full: r.e_mp2_full,
            e_sr_mp2: r.e_sr_mp2,
            e_lr_mp2: r.e_lr_mp2,
            e_dmp2_lr: r.e_dmp2_lr,
            e_drpa_lr: r.e_drpa_lr,
            e_delta_drpa_full: r.e_delta_drpa_full,
            e_delta_drpa_sr: r.e_delta_drpa_sr,
            full: r.full.into(),
            lr: r.lr.into(),
            sr: r.sr.into(),
            scf_jk: jk.mode.as_str().to_string(),
            jk_label: jk.label(cfg_rhf.k_builder),
            jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
            matched: r.matched,
            lr_aux: r.lr_aux,
            certificate_data,
        });
    }
    if is_scan {
        Ok(out
            .into_iter()
            .map(|r| Py::new(py, r))
            .collect::<PyResult<Vec<_>>>()?
            .into_pyobject(py)?
            .into_any()
            .unbind())
    } else {
        let r = out.pop().expect("one result");
        Ok(Py::new(py, r)?.into_any())
    }
}

/// The input error `why` when a matched run meets something it does not do.
fn refuse_matched(
    matched: &Option<ferric_rpa::rs_mp2_rpa_matched::MatchedLocal>,
    unsupported: bool,
    why: &str,
) -> PyResult<()> {
    if matched.is_some() && unsupported {
        return Err(crate::errors::input_err(why.to_string()));
    }
    Ok(())
}

/// The rings keyword; omitted is "needed".
fn ring_selection(rings: Option<&str>) -> PyResult<ferric_rpa::RingSelection> {
    match rings.unwrap_or("needed") {
        "needed" => Ok(ferric_rpa::RingSelection::Needed),
        "all" => Ok(ferric_rpa::RingSelection::All),
        other => Err(crate::errors::input_err(format!(
            "unknown rings \"{other}\"; expected \"needed\" or \"all\""
        ))),
    }
}

/// `local_matched_eps` and `local_switch_ratio`, validated; `None` is the
/// exact run. `small_set`: a key of the smaller long-range fitting set is given.
fn matched_local(
    eps: Option<f64>,
    ratio: Option<f64>,
    mol: &PyMolecule,
    rings: Option<&str>,
    small_set: bool,
) -> PyResult<Option<ferric_rpa::rs_mp2_rpa_matched::MatchedLocal>> {
    let Some(eps) = eps else {
        return match ratio {
            None => Ok(None),
            Some(_) => Err(crate::errors::input_err(
                "local_switch_ratio is read only with local_matched_eps",
            )),
        };
    };
    let mut m = ferric_rpa::rs_mp2_rpa_matched::MatchedLocal::new(eps);
    m.switch_ratio = ratio.unwrap_or(m.switch_ratio);
    m.validate()
        .map_err(|e| crate::errors::input_err(e.to_string()))?;
    let m = Some(m);
    refuse_matched(
        &m,
        mol.inner.multiplicity != 1 || rings == Some("all"),
        "local_matched_eps needs a closed-shell molecule and computes the long-range ring only: \
         drop rings=\"all\", or drop local_matched_eps",
    )?;
    refuse_matched(
        &m,
        small_set,
        "local_matched_eps fits the long range in the full set: drop lr_aux_threshold (with \
         lr_local_fit and lr_propagator), or drop local_matched_eps",
    )?;
    Ok(m)
}

/// Every given value of a split's parameters is finite and positive.
fn check_axes(axes: [(&str, &Option<Vec<f64>>); 3]) -> PyResult<()> {
    for (name, values) in axes {
        let bad = |w: &&f64| !(w.is_finite() && **w > 0.0);
        if let Some(w) = values.iter().flatten().find(bad) {
            return Err(crate::errors::input_err(format!(
                "{name} must be finite and > 0 (got {w})"
            )));
        }
    }
    Ok(())
}

/// The local fit and its response: the propagator window needs the fit.
fn local_fit(
    fit: Option<(f64, f64)>,
    propagator: Option<(f64, f64)>,
) -> PyResult<Option<ferric_rpa::lr_local_fit::LrLocalFit>> {
    let response =
        propagator.map(|propagator| ferric_rpa::lr_local_response::LrLocalResponse { propagator });
    match (fit, response) {
        (None, Some(_)) => Err(crate::errors::input_err(
            "lr_propagator needs lr_local_fit: the local response reads the local fit",
        )),
        (fit, response) => Ok(
            fit.map(|(inner, outer)| ferric_rpa::lr_local_fit::LrLocalFit {
                inner,
                outer,
                response,
            }),
        ),
    }
}

/// A given `lr_aux_threshold` must be usable.
fn check_lr_aux_threshold(threshold: Option<f64>) -> PyResult<()> {
    threshold.map_or(Ok(()), |t| {
        ferric_integrals::long_range_aux::check_threshold(t)
            .map_err(|e| crate::errors::input_err(e.to_string()))
    })
}

/// `lr_aux_threshold` serves formulation "lr-rings" only.
fn refuse_small_set_of_rings(
    threshold: Option<f64>,
    forms: &[ferric_rpa::RsMp2RpaFormulation],
) -> PyResult<()> {
    let other =
        |f: &ferric_rpa::RsMp2RpaFormulation| *f != ferric_rpa::RsMp2RpaFormulation::LrRings;
    if threshold.is_some() && forms.iter().any(other) {
        return Err(crate::errors::input_err(
            "lr_aux_threshold belongs to formulation \"lr-rings\": \"mixed-rings\" has no \
             long-range ring to compute in a smaller set",
        ));
    }
    Ok(())
}

/// A scalar-or-sequence keyword: `(values, was_sequence)`; `None` is absent.
/// A sequence must be non-empty.
fn rs_scan_axis<'py, T: pyo3::conversion::FromPyObjectOwned<'py>>(
    obj: Option<&Bound<'py, PyAny>>,
    name: &str,
) -> PyResult<(Option<Vec<T>>, bool)> {
    let Some(o) = obj.filter(|o| !o.is_none()) else {
        return Ok((None, false));
    };
    if let Ok(x) = o.extract::<T>() {
        return Ok((Some(vec![x]), false));
    }
    let v: Vec<T> = o.extract().map_err(|_| {
        crate::errors::input_err(format!(
            "{name} must be a scalar or a sequence of the same type"
        ))
    })?;
    if v.is_empty() {
        return Err(crate::errors::input_err(format!(
            "{name} must not be an empty list"
        )));
    }
    Ok((Some(v), true))
}

// ── PDEP-RPA ──

#[pyclass(frozen)]
#[pyo3(name = "PdepRpaResult")]
pub(crate) struct PyPdepRpaResult {
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    /// Ring correlation energy, without `e_singles`.
    #[pyo3(get)]
    pub(crate) e_rpa: f64,
    /// Second-order singles energy of a ROHF reference, in `total_energy`;
    /// None for RHF, UHF and Kohn-Sham references.
    #[pyo3(get)]
    pub(crate) e_singles: Option<f64>,
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    #[pyo3(get)]
    pub(crate) n_eigenpotentials: usize,
    #[pyo3(get)]
    pub(crate) e_rpa_dft_diag: Option<f64>,
    /// Whether the static-dielectric eigensolve gave eigenpairs. Always true
    /// here: these runs diagonalize the whole matrix once. `false` would mean
    /// Ritz pairs of a projection on part of the auxiliary space.
    #[pyo3(get)]
    pub(crate) eigensolver_converged: bool,
    pub(crate) eigenvalues_static: Vec<f64>,
    pub(crate) eigenpotentials: Array2<f64>,
    pub(crate) dressed_eigenvectors: Array2<f64>,
    pub(crate) inv_dielectric_freq: Option<ferric_rpa::InverseDielectric>,
    pub(crate) route: &'static str,
    pub(crate) quad_freqs: Vec<f64>,
    pub(crate) quad_weights: Vec<f64>,
    pub(crate) eigenvalues_freq: Array2<f64>,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
    /// The property bundle (`properties=True` / `export_npz=`), else `None`.
    pub(crate) props: Option<ferric_rpa::property_bundle::PdepProperties>,
    /// Warnings of the property computation (also printed to stderr).
    pub(crate) property_warnings: Vec<String>,
    /// Paths of the files `export_npz` / `export_eigpot_prefix` wrote.
    pub(crate) written_files: Vec<String>,
    /// Reference AO density / MO coefficients / orbital energies, kept with the
    /// property bundle (the NPZ's `density_matrix`, `mo_coeffs`,
    /// `orbital_energies`).
    pub(crate) density_matrix: Option<Array2<f64>>,
    pub(crate) mo_coeffs: Option<Array2<f64>>,
    pub(crate) orbital_energies: Option<Vec<f64>>,
    /// `dE_total/dR` (natoms x 3, Hartree/Bohr) when solved with `with_gradient=True`.
    pub(crate) gradient_data: Option<Array2<f64>>,
}

/// Getter body: `Some(array)` from an optional property, else `None`.
macro_rules! prop_array {
    ($self:ident, $py:ident, $field:ident, |$v:ident| $flat:expr, $shape:expr) => {
        match $self.props.as_ref().and_then(|p| p.$field.as_ref()) {
            Some($v) => Ok(Some(nd($py, $flat, &$shape)?)),
            None => Ok(None),
        }
    };
}

stored_method_result!(PyPdepRpaResult, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyPdepRpaResult {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Analytic nuclear gradient of `total_energy` (RHF + RI-dRPA) as an
    /// (natoms, 3) array in Hartree/Bohr, rows in the Molecule's atom order;
    /// `None` unless the result came from `run_pdep_rpa(..., with_gradient=True)`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.gradient_data
            .as_ref()
            .map(|g| PyArray2::from_array(py, g))
    }
    /// Static dielectric eigenvalues λ_α(0), length M (sorted descending).
    /// Plot `λ - 1` vs α on a log scale for a scree plot of the PDEP basis.
    #[getter]
    fn eigenvalues_static<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.eigenvalues_static)
    }
    /// PDEP eigenpotential coefficients in the RI auxiliary basis, shape (naux, M).
    /// Column α gives the density ρ_α(r) = Σ_P c_α^P χ_P(r), whose Coulomb
    /// potential is the eigenpotential (see `response_modes`). Orthonormal in
    /// the aux metric V = (P|Q) (cᵀVc = I), with cᵀ(V+Π)c = diag(λ_α(0)).
    #[getter]
    fn eigenpotentials<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_owned_array(py, self.eigenpotentials.clone())
    }
    /// Static eigenvectors in the V^{-1/2}-dressed RI basis, shape (naux, M),
    /// before the back-transformation that gives `eigenpotentials`. Empty
    /// (0 columns) on the "aux-basis-log-det" route, which runs no eigensolve.
    #[getter]
    fn dressed_eigenvectors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_owned_array(py, self.dressed_eigenvectors.clone())
    }
    /// Per-frequency dynamic inverse-dielectric matrices W̃_d(iω_k) =
    /// ε̃_proj⁻¹ − I in the fixed PDEP eigenvector basis (length N_quad, each
    /// (M, M)). None unless `run_pdep_rpa(with_inv_dielectric_freq=True)`.
    #[getter]
    fn inv_dielectric_freq<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Vec<Bound<'py, PyArray2<f64>>>>> {
        let Some(w) = &self.inv_dielectric_freq else {
            return Ok(None);
        };
        let w = w.to_matrices().map_err(crate::make_err)?;
        let arrays = w.into_iter().map(|a| PyArray2::from_owned_array(py, a));
        Ok(Some(arrays.collect()))
    }
    /// Which construction produced `e_rpa`: "static-eigenbasis" (PDEP
    /// eigensolve of ε(0), frequency loop in the kept modes) or
    /// "aux-basis-log-det" (ln det(1 + Π) − tr Π per frequency in the
    /// auxiliary basis, no eigensolve, every mode kept).
    #[getter]
    fn route(&self) -> &'static str {
        self.route
    }
    /// Imaginary-frequency quadrature points ω_k.
    #[getter]
    fn quad_freqs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.quad_freqs)
    }
    /// Imaginary-frequency quadrature weights w_k.
    #[getter]
    fn quad_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.quad_weights)
    }
    /// λ_α(iω_k) tensor, shape (N_quad, M).
    #[getter]
    fn eigenvalues_freq<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_owned_array(py, self.eigenvalues_freq.clone())
    }

    // ── property bundle (run_pdep_rpa(properties=True) / export_npz=) ──
    // Names are the NPZ keys. `None` = not requested, or failed (see
    // `property_gaps`).

    /// Reference AO density matrix, shape (nao, nao) (property bundle only,
    /// unless `compute_density_matrix=False`).
    #[getter]
    fn density_matrix<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.density_matrix
            .as_ref()
            .map(|d| PyArray2::from_owned_array(py, d.clone()))
    }
    /// Reference MO coefficients, shape (nao, nmo) (property bundle only).
    #[getter]
    fn mo_coeffs<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.mo_coeffs
            .as_ref()
            .map(|d| PyArray2::from_owned_array(py, d.clone()))
    }
    /// Reference orbital energies, shape (nmo,), Hartree (property bundle only).
    #[getter]
    fn orbital_energies<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.orbital_energies
            .as_ref()
            .map(|e| PyArray1::from_slice(py, e))
    }
    /// Requested properties that failed to compute (empty if none or if the
    /// bundle was not requested).
    #[getter]
    fn property_gaps(&self) -> Vec<String> {
        self.props
            .as_ref()
            .map(|p| p.gaps.clone())
            .unwrap_or_default()
    }
    /// Warnings raised while computing the property bundle (TS C6 skipped,
    /// a property failed, ...), as printed to stderr.
    #[getter]
    fn property_warnings(&self) -> Vec<String> {
        self.property_warnings.clone()
    }
    /// Files written by `export_npz=` and `export_eigpot_prefix=`.
    #[getter]
    fn written_files(&self) -> Vec<String> {
        self.written_files.clone()
    }
    /// ESP at the nuclei, shape (N,), a.u. (own nucleus excluded).
    #[getter]
    fn esp_atoms<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, esp_atoms, |v| v.clone(), [v.len()])
    }
    /// ESP on the vdW surface shell (`compute_esp_surface=True`), shape (npts,).
    #[getter]
    fn esp_surface<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, esp_surface, |v| v.clone(), [v.len()])
    }
    /// Points of `esp_surface`, shape (npts, 3), Bohr.
    #[getter]
    fn esp_points<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(
            self,
            py,
            esp_points,
            |v| v.iter().copied().collect(),
            [v.nrows(), 3]
        )
    }
    /// Electric field at the nuclei, shape (N, 3), a.u.
    #[getter]
    fn electric_field<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(
            self,
            py,
            electric_field,
            |v| v.iter().flatten().copied().collect(),
            [v.len(), 3]
        )
    }
    /// Molecular static PDEP-RPA polarizability, shape (3, 3), a.u.
    #[getter]
    fn alpha_tensor<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, alpha_tensor, |v| flat3(v), [3, 3])
    }
    /// Per-atom intrinsic Becke polarizability, shape (N, 3, 3), a.u. Charge
    /// transfer excluded; `alpha_ct` is the remainder.
    #[getter]
    fn alpha_atomic<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(
            self,
            py,
            alpha_atomic,
            |v| v.iter().flat_map(flat3).collect(),
            [v.len(), 3, 3]
        )
    }
    /// Charge-transfer remainder `alpha_tensor - alpha_atomic.sum(0)`, (3, 3).
    #[getter]
    fn alpha_ct<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, alpha_ct, |v| flat3(v), [3, 3])
    }
    /// Molecular dipole, shape (3,), a.u.
    #[getter]
    fn dipole<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, dipole, |v| v.to_vec(), [3])
    }
    /// Löwdin charges, shape (N,).
    #[getter]
    fn lowdin_charges<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, lowdin, |v| v.clone(), [v.len()])
    }
    /// Hirshfeld charges (same-basis free-atom SCF proatoms), shape (N,).
    #[getter]
    fn hirshfeld_charges<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, hirshfeld, |v| v.clone(), [v.len()])
    }
    /// Atoms (ascending indices) whose Hirshfeld proatom was the crude
    /// single-Slater model because their free-atom SCF failed; `[]` when none
    /// did, `None` when the Hirshfeld charges were not computed.
    #[getter]
    fn hirshfeld_fallback_atoms(&self) -> Option<Vec<usize>> {
        self.props
            .as_ref()
            .and_then(|p| p.hirshfeld_fallback_atoms.clone())
    }
    /// Mulliken charges, shape (N,).
    #[getter]
    fn mulliken_charges<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, mulliken, |v| v.clone(), [v.len()])
    }
    /// CHELPG charges, shape (N,).
    #[getter]
    fn chelpg_charges<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, chelpg, |v| v.clone(), [v.len()])
    }
    /// RESP charges, shape (N,).
    #[getter]
    fn resp_charges<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, resp, |v| v.clone(), [v.len()])
    }
    /// Orbital centroids, shape (nmo, 3), Bohr.
    #[getter]
    fn orbital_centers<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(
            self,
            py,
            orbital_centers,
            |v| v.iter().copied().collect(),
            [v.nrows(), 3]
        )
    }
    /// Orbital spreads, shape (nmo,), Bohr.
    #[getter]
    fn orbital_spreads<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, orbital_spreads, |v| v.clone(), [v.len()])
    }
    /// Electronic-density second moment about the origin, shape (3, 3).
    #[getter]
    fn density_second_moment<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(
            self,
            py,
            density_second_moment,
            |v| v.iter().copied().collect(),
            [3, 3]
        )
    }
    /// Imaginary-frequency nodes of the C6 quadrature, shape (nfreq,).
    #[getter]
    fn c6_freqs<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, c6, |c| c.freqs.clone(), [c.freqs.len()])
    }
    /// Quadrature weights matching `c6_freqs`.
    #[getter]
    fn c6_weights<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(self, py, c6, |c| c.weights.clone(), [c.weights.len()])
    }
    /// Per-atom-PAIR isotropic C6, shape (N, N). A partition convention (see
    /// `c6_partition`); `c6_iso.sum()` is NOT the molecular C6.
    #[getter]
    fn c6_iso<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(
            self,
            py,
            c6,
            |c| c.c6_iso.iter().copied().collect(),
            [c.c6_iso.nrows(), c.c6_iso.ncols()]
        )
    }
    /// Per-atom-pair anisotropic C6, shape (N, N, 3, 3).
    #[getter]
    fn c6_aniso<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(
            self,
            py,
            c6,
            |c| c.c6_aniso.iter().flatten().flat_map(flat3).collect(),
            [c.c6_aniso.len(), c.c6_aniso.len(), 3, 3]
        )
    }
    /// Per-atom dynamic polarizability α^A(iω), shape (N, nfreq, 3, 3).
    #[getter]
    fn alpha_atomic_dynamic<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        prop_array!(
            self,
            py,
            c6,
            |c| c
                .alpha_atomic_dynamic
                .iter()
                .flatten()
                .flat_map(flat3)
                .collect(),
            [c.alpha_atomic_dynamic.len(), c.freqs.len(), 3, 3]
        )
    }
    /// Dynamic charge-transfer remainder, shape (nfreq, 3, 3) (`c6_source="pdep"` only).
    #[getter]
    fn alpha_ct_dynamic<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        match self
            .props
            .as_ref()
            .and_then(|p| p.c6.as_ref())
            .and_then(|c| c.alpha_ct_dynamic.as_ref())
        {
            Some(v) => Ok(Some(nd(
                py,
                v.iter().flat_map(flat3).collect(),
                &[v.len(), 3, 3],
            )?)),
            None => Ok(None),
        }
    }
    /// Molecular isotropic C6 (a.u.): the DOSD-comparable observable,
    /// partition-independent.
    #[getter]
    fn c6_molecular_iso(&self) -> Option<f64> {
        self.props.as_ref()?.c6.as_ref().map(|c| c.c6_molecular_iso)
    }
    /// Atomic partition behind the per-atom C6 arrays ("becke" / "hirshfeld").
    #[getter]
    fn c6_partition(&self) -> Option<&'static str> {
        self.props.as_ref()?.c6.as_ref().map(|c| c.partition)
    }
    /// α(iω) source behind the per-atom C6 arrays ("ts" / "pdep" / "mbd").
    #[getter]
    fn c6_source(&self) -> Option<&'static str> {
        self.props.as_ref()?.c6.as_ref().map(|c| c.source)
    }
    /// Functional of the free atoms behind the "ts" / "mbd" volume ratios;
    /// `None` for "pdep".
    #[getter]
    fn free_atom_functional(&self) -> Option<&str> {
        let c6 = self.props.as_ref()?.c6.as_ref()?;
        c6.free_atom_functional.as_deref()
    }

    /// Write a scree plot of the static dielectric eigenvalues to `path` (PNG).
    ///
    /// Plots `|λ_α(0) - 1|` on a log y-axis against eigenpotential index α.
    /// The shape of this curve diagnoses how aggressively PDEP can be truncated.
    /// Pure-Python implementation: dispatches to matplotlib via the GIL.
    #[pyo3(signature = (path, title=None))]
    fn save_scree_plot(&self, py: Python<'_>, path: &str, title: Option<&str>) -> PyResult<()> {
        let mpl = py.import("matplotlib")?;
        mpl.call_method1("use", ("Agg",))?;
        let plt = py.import("matplotlib.pyplot")?;

        let fig = plt.call_method0("figure")?;
        let _ax = fig.call_method0("gca")?;
        let alphas: Vec<usize> = (0..self.eigenvalues_static.len()).collect();
        let deviations: Vec<f64> = self
            .eigenvalues_static
            .iter()
            .map(|&l| (l - 1.0).abs())
            .collect();
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("marker", "o")?;
        kwargs.set_item("markersize", 3)?;
        kwargs.set_item("linewidth", 1)?;
        plt.call_method("semilogy", (alphas, deviations), Some(&kwargs))?;
        plt.call_method1("xlabel", ("Eigenpotential index α",))?;
        plt.call_method1("ylabel", ("|λ_α(0) − 1|",))?;
        let default_title = format!(
            "PDEP scree: {} eigenpotentials, E_c(RPA) = {:.6} Ha",
            self.n_eigenpotentials, self.e_rpa,
        );
        plt.call_method1("title", (title.unwrap_or(&default_title),))?;
        plt.call_method0("grid")?;
        let save_kwargs = pyo3::types::PyDict::new(py);
        save_kwargs.set_item("dpi", 120)?;
        save_kwargs.set_item("bbox_inches", "tight")?;
        plt.call_method("savefig", (path,), Some(&save_kwargs))?;
        plt.call_method0("close")?;
        Ok(())
    }
    fn __repr__(&self) -> String {
        format!(
            "PdepRpaResult(total_energy={:.10}, e_rpa={:.10}, n_eigenpotentials={})",
            self.total_energy, self.e_rpa, self.n_eigenpotentials,
        )
    }
    fn __str__(&self) -> String {
        format!(
            "PDEP-RPA Total Energy: {:.10} Ha (RHF: {:.10}, E_RPA: {:.10}, {} eigenpotentials, converged: {})",
            self.total_energy, self.rhf_energy, self.e_rpa, self.n_eigenpotentials, self.eigensolver_converged,
        )
    }
}

/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` solves.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
///
/// `with_inv_dielectric_freq=True` also returns the per-frequency
/// inverse-dielectric matrices (`result.inv_dielectric_freq`, N_quad x M x M
/// doubles). It keeps the static-eigenbasis route (`result.route`).
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None,
    frozen_core=None, n_quad=None, quadrature=None, u0=None,
    trunc_thresh=None, eigensolver_conv_thresh=None,
    run_diagnostics=false, k_builder=None, chi0_sparsity=None,
    memory_budget_gb=None, point_charges=None, external_field=None,
    solvent=None, pcm_lebedev_order=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None,
    properties=false, export_npz=None, allow_partial_npz=false,
    compute_esp=None, compute_esp_surface=None, esp_surface_vdw_scale=None,
    esp_surface_n_angular=None, compute_polarizability=None,
    compute_electric_field=None, compute_alpha_atomic=None,
    compute_density_matrix=None, compute_dipole=None,
    compute_lowdin_charges=None, compute_hirshfeld_charges=None,
    compute_mulliken_charges=None, compute_chelpg_charges=None,
    compute_resp_charges=None, compute_c6=None, c6_source=None,
    c6_partition=None, df_j_aux=None, df_k_aux=None,
    export_eigpot_prefix=None, export_eigpot_count=None,
    cube_spacing=None, cube_margin=None, with_gradient=false,
    with_inv_dielectric_freq=false,scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None, chi0_backend=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pdep_rpa(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    n_quad: Option<usize>,
    quadrature: Option<&str>,
    u0: Option<f64>,
    trunc_thresh: Option<f64>,
    eigensolver_conv_thresh: Option<f64>,
    run_diagnostics: bool,
    k_builder: Option<&str>,
    chi0_sparsity: Option<&str>,
    memory_budget_gb: Option<f64>,
    point_charges: Option<Vec<(f64, f64, f64, f64)>>,
    external_field: Option<(f64, f64, f64)>,
    solvent: Option<&Bound<'_, PyAny>>,
    pcm_lebedev_order: Option<usize>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    properties: bool,
    export_npz: Option<&str>,
    allow_partial_npz: bool,
    compute_esp: Option<bool>,
    compute_esp_surface: Option<bool>,
    esp_surface_vdw_scale: Option<f64>,
    esp_surface_n_angular: Option<usize>,
    compute_polarizability: Option<bool>,
    compute_electric_field: Option<bool>,
    compute_alpha_atomic: Option<bool>,
    compute_density_matrix: Option<bool>,
    compute_dipole: Option<bool>,
    compute_lowdin_charges: Option<bool>,
    compute_hirshfeld_charges: Option<bool>,
    compute_mulliken_charges: Option<bool>,
    compute_chelpg_charges: Option<bool>,
    compute_resp_charges: Option<bool>,
    compute_c6: Option<bool>,
    c6_source: Option<&str>,
    c6_partition: Option<&str>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    export_eigpot_prefix: Option<&str>,
    export_eigpot_count: Option<usize>,
    cube_spacing: Option<f64>,
    cube_margin: Option<f64>,
    with_gradient: bool,
    with_inv_dielectric_freq: bool,
    scf_df_guess: Option<bool>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    scf_ri_k_local: Option<f64>,
    chi0_backend: Option<&str>,
) -> PyResult<PyPdepRpaResult> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_pdep_rpa",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let reference_file = ReferenceFile::new(
        "run_pdep_rpa",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let prop_kwargs = PropertyKwargs {
        properties,
        export_npz: export_npz.is_some(),
        compute_esp,
        compute_esp_surface,
        esp_surface_vdw_scale,
        esp_surface_n_angular,
        compute_polarizability,
        compute_electric_field,
        compute_alpha_atomic,
        compute_density_matrix,
        compute_dipole,
        compute_lowdin_charges,
        compute_hirshfeld_charges,
        compute_mulliken_charges,
        compute_chelpg_charges,
        compute_resp_charges,
        compute_c6,
        c6_source: c6_source.map(str::to_string),
        c6_partition: c6_partition.map(str::to_string),
    };
    // Validated before the SCF: a bad c6_source / c6_partition or a property
    // switch without the bundle requested raises ValueError up front.
    let prop_request = prop_kwargs.request()?;
    let cubes = cube_spec(
        export_eigpot_prefix,
        export_eigpot_count,
        cube_spacing,
        cube_margin,
    )?;
    if with_gradient {
        refuse_pdep_rpa_gradient(&GradientScope {
            who: "run_pdep_rpa",
            multiplicity: mol.inner.multiplicity,
            trunc_thresh,
            chi0_sparsity,
            chi0_backend,
            k_builder,
            df_aux: df_aux.any(),
            environment: point_charges.is_some() || external_field.is_some() || solvent.is_some(),
            properties: prop_request.is_some() || cubes.is_some(),
            run_diagnostics,
        })?;
    }

    use ferric_rpa::{run_pdep_rpa_on, PdepRpaConfig};
    let cfg = PdepRpaConfig {
        run_diagnostics,
        // Off by default: the stack is N_quad x M^2 doubles the energy does
        // not need, and asking for it keeps the static-eigenbasis route.
        need_inv_dielectric_freq: with_inv_dielectric_freq,
        ..crate::gw::PdepArgs {
            frozen_core: frozen_core.unwrap_or(0),
            n_quad,
            quadrature,
            u0,
            trunc_thresh,
            eigensolver_conv_thresh,
            chi0_sparsity,
            chi0_backend,
            memory_budget_gb,
        }
        .for_rpa()?
    };

    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let (mol, op) = (sys.mol(), sys.op());
    // The reference SCF must see the ENVIRONMENT, or the dielectric response
    // computed from it is that of an isolated molecule. Screening a
    // ligand-pocket interaction needs the response of the ligand AS IT SITS
    // IN THE POCKET, so the point charges have to reach this SCF.
    // Parsed before the reference config, which parses `k_builder` last.
    let pcm = build_pcm_config(solvent, pcm_lebedev_order)?;
    let mut scf_config = rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    if with_gradient && scf_density_conv.is_none() {
        // The analytic gradient's reference setting (`rpa_analytic_gradient`,
        // the CLI optimize path): an energy-grade density threshold leaves
        // an SCF residual that the Z-vector does not remove.
        scf_config.set_density_conv(1e-9);
    }
    // Same opt-out spellings as run_rhf; unset is the exact four-centre J/K.
    let mut scf_config = df_aux.apply(scf_config)?;
    scf_config.external_potential = build_external_potential(point_charges, external_field);
    scf_config.pcm = pcm;
    let df_guess =
        crate::scf::reference_plan("run_pdep_rpa", scf_df_guess, &scf_config, sys.mol())?;
    let (rhf, read_from) = solve_rhf_reference(
        reference_file.as_ref(),
        "run_pdep_rpa",
        &sys,
        &scf_config,
        &df_guess,
    )?;

    let r = run_pdep_rpa_on(&dfbs, &rhf, &cfg).map_err(make_err)?;
    if !r.eigensolver_converged {
        eprintln!(
            "warning: PDEP-RPA eigensolver was confined to part of the auxiliary space \
             (eigenvalues_static/eigenpotentials are Ritz pairs of unknown error)"
        );
    }
    let gradient_data = if with_gradient {
        Some(
            py.detach(|| pdep_rpa_total_gradient(&dfbs, &rhf, &cfg))
                .map_err(make_err)?,
        )
    } else {
        None
    };
    let certificate_data = ferric_core::certificate::with_anchor_envelope(
        ferric_rpa::certificate::pdep_rpa_certificate(
            &with_read_route(
                reference_certificate(mol, &rhf, &scf_config, &basis_set.inner),
                read_from,
            ),
            &auxbasis.inner.name,
            &cfg,
            &r,
        ),
        ferric_rpa::certificate::rpa_anchor_name(ferric_rpa::certificate::rpa_kind_of(&r)),
        mol,
        &basis_set.inner,
        Some(&auxbasis.inner),
    );
    let cert_json = certificate_data.to_json().to_string();
    let out = run_property_bundle(
        py,
        &BundleJob {
            ctx: sys.ctx(),
            mol,
            bs: &basis_set.inner,
            aux_bs: &auxbasis.inner,
            dfbs: &dfbs,
            rhf: &rhf,
            op,
            rpa_cfg: &cfg,
            scf_config: &scf_config,
            request: prop_request,
            export_npz,
            allow_partial_npz,
            cubes,
        },
        &r,
        &cert_json,
    )?;
    Ok(PyPdepRpaResult {
        certificate_data,
        props: out.props,
        property_warnings: out.warnings,
        written_files: out.written,
        density_matrix: out.density_matrix,
        mo_coeffs: out.mo_coeffs,
        orbital_energies: out.orbital_energies,
        gradient_data,
        rhf_energy: rhf.energy,
        e_rpa: r.e_rpa,
        e_singles: r.e_singles,
        total_energy: rhf.energy + r.e_corr_total(),
        n_eigenpotentials: r.n_eigenpotentials,
        e_rpa_dft_diag: r.e_rpa_dft_diag,
        eigensolver_converged: r.eigensolver_converged,
        eigenvalues_static: r.eigenvalues_static,
        eigenpotentials: r.eigenpotentials,
        dressed_eigenvectors: r.dressed_eigenvectors,
        inv_dielectric_freq: r.inv_dielectric_freq,
        route: r.route.as_str(),
        quad_freqs: r.quad_freqs,
        quad_weights: r.quad_weights,
        eigenvalues_freq: r.eigenvalues_freq,
    })
}

/// Open-shell PDEP-RPA (U-PDEP-RPA): the RPA correlation energy from the
/// spin-summed dielectric `eps = I + Pi_alpha + Pi_beta`
/// (`ferric_rpa::run_u_pdep_rpa`), on a UHF reference (default) or a ROHF one
/// (`reference="rohf"`, semi-canonicalized per spin). The quadrature,
/// truncation and eigensolver keywords and their defaults are `run_pdep_rpa`'s.
///
/// The reference is solved here with `run_uhf` / `run_rohf`'s settings;
/// `scf_mom_after_iter` is `run_uhf`'s `mom_after_iter` (default 0).
/// To use a reference the caller converged
/// (another guess, another stationary point), pass its spin densities as
/// `dm0=(D_alpha, D_beta)` (`run_uhf`'s `dm0`): a converged pair restarts at
/// that solution. Or save / read it through the reference-file keywords
/// (`run_u_gw`'s). `dm0` together with a reference-file keyword is refused.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None, *,
    reference=None, dm0=None,
    frozen_core=None, n_quad=None, quadrature=None, u0=None,
    trunc_thresh=None, eigensolver_conv_thresh=None,
    k_builder=None, chi0_sparsity=None, chi0_backend=None, df_j_aux=None, df_k_aux=None,
    memory_budget_gb=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None,
    save_reference=None, read_reference=None, reference_file=None,
    read_reference_other_build=false, scf_ri_k_local=None, energy_only=false,
    scf_mom_after_iter=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_u_pdep_rpa(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    reference: Option<&str>,
    dm0: Option<&Bound<'_, PyAny>>,
    frozen_core: Option<FrozenCoreArg>,
    n_quad: Option<usize>,
    quadrature: Option<&str>,
    u0: Option<f64>,
    trunc_thresh: Option<f64>,
    eigensolver_conv_thresh: Option<f64>,
    k_builder: Option<&str>,
    chi0_sparsity: Option<&str>,
    chi0_backend: Option<&str>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    scf_ri_k_local: Option<f64>,
    energy_only: bool,
    scf_mom_after_iter: Option<usize>,
) -> PyResult<PyPdepRpaResult> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_u_pdep_rpa",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    use ferric_rpa::config::Chi0Sparsity;
    const WHO: &str = "run_u_pdep_rpa";
    // Every keyword is checked before the SCF.
    let spin = crate::gw::parse_open_shell_reference(reference, "run_pdep_rpa")?;
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let reference_file = ReferenceFile::new(
        WHO,
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    if dm0.is_some() && reference_file.is_some() {
        return Err(crate::errors::input_err(format!(
            "{WHO}: dm0 names the reference's starting density and a reference-file keyword \
             names a stored reference; pass one of them"
        )));
    }
    if n_quad == Some(0) {
        return Err(crate::errors::input_err(format!(
            "{WHO}: n_quad must be at least 1 (got 0)"
        )));
    }
    let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
    let cfg = ferric_rpa::PdepRpaConfig {
        need_eigenvalues_freq: !energy_only,
        ..crate::gw::PdepArgs {
            frozen_core: frozen_core.unwrap_or(0),
            n_quad,
            quadrature,
            u0,
            trunc_thresh,
            eigensolver_conv_thresh,
            chi0_sparsity,
            chi0_backend,
            memory_budget_gb,
        }
        .for_rpa()?
    };
    if let Chi0Sparsity::BoysScreened { .. } = cfg.chi0_sparsity {
        return Err(crate::errors::input_err(format!(
            "{WHO}: chi0_sparsity {:?} is the Boys-screened chi0, which is closed-shell only; \
             use chi0_sparsity=\"dense\" (or run_pdep_rpa on a closed shell)",
            cfg.chi0_sparsity
        )));
    }
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let dm0 = match dm0 {
        Some(d) => {
            let n_spin = spin_counts(sys.mol(), WHO)?;
            crate::blocks::checked_dm0_spin(Some(d), sys.basis(), n_spin, WHO)?
        }
        None => None,
    };
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let mut scf_config = df_aux.apply(rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?)?;
    scf_config.mom_after_iter = scf_mom_after_iter.unwrap_or(0);
    let (scf, read_from) = match dm0 {
        Some(d) => {
            let kind = match spin {
                ferric_scf::Spin::RestrictedOpen => crate::blocks::OpenShell::Rohf,
                _ => crate::blocks::OpenShell::Uhf,
            };
            // A supplied density names the starting state: hold its occupied
            // set from the first iteration, or the aufbau steps refill a
            // non-aufbau hole. An explicit `scf_mom_after_iter` is the
            // caller's own choice and is kept. ROHF has no such
            // reference (MomReference::Initial is UHF/UKS only), so its
            // occupation follows aufbau from the density's orbitals.
            if matches!(kind, crate::blocks::OpenShell::Uhf) && scf_mom_after_iter.is_none() {
                scf_config.mom_reference = ferric_scf::mom::MomReference::Initial;
            }
            let (r, _) =
                crate::blocks::solve_open_shell(py, kind, &sys, &scf_config, None, Some(&d))?;
            (r.into_converged().map_err(make_err)?, None)
        }
        None => crate::reference_file::solve_open_shell_reference(
            reference_file.as_ref(),
            &sys,
            &scf_config,
            spin,
        )?,
    };
    let r = py
        .detach(|| {
            let fit = ferric_mo::omega_ri::RiFit::Coulomb;
            if energy_only {
                ferric_rpa::run_u_pdep_rpa_energy_on(&dfbs, &scf, &cfg, &fit)
            } else {
                ferric_rpa::run_u_pdep_rpa_fitted_on(&dfbs, &scf, &cfg, &fit)
            }
        })
        .map_err(make_err)?;
    if !r.eigensolver_converged {
        eprintln!(
            "warning: U-PDEP-RPA eigensolver was confined to part of the auxiliary space \
             (eigenvalues_static/eigenpotentials are Ritz pairs of unknown error)"
        );
    }
    let emol = sys.mol();
    let certificate_data = ferric_rpa::certificate::pdep_rpa_certificate(
        &with_read_route(
            reference_certificate(emol, &scf, &scf_config, &basis_set.inner),
            read_from,
        ),
        &auxbasis.inner.name,
        &cfg,
        &r,
    );
    Ok(PyPdepRpaResult {
        certificate_data,
        props: None,
        property_warnings: Vec::new(),
        written_files: Vec::new(),
        density_matrix: None,
        mo_coeffs: None,
        orbital_energies: None,
        gradient_data: None,
        rhf_energy: scf.energy,
        e_rpa: r.e_rpa,
        e_singles: r.e_singles,
        total_energy: scf.energy + r.e_corr_total(),
        n_eigenpotentials: r.n_eigenpotentials,
        e_rpa_dft_diag: r.e_rpa_dft_diag,
        eigensolver_converged: r.eigensolver_converged,
        eigenvalues_static: r.eigenvalues_static,
        eigenpotentials: r.eigenpotentials,
        dressed_eigenvectors: r.dressed_eigenvectors,
        inv_dielectric_freq: r.inv_dielectric_freq,
        route: r.route.as_str(),
        quad_freqs: r.quad_freqs,
        quad_weights: r.quad_weights,
        eigenvalues_freq: r.eigenvalues_freq,
    })
}

// ── RPAx (TDHF-kernel) correlation energy ──

/// `operator=` of [`run_rpax`]: a name (`"coulomb"`), `(name, omega)` for
/// erf/erfc, or `(name, omega, r0)` for terf/terfc, in the raw Bohr units
/// of [`crate::integrals::resolve_operator`].
#[derive(FromPyObject)]
pub(crate) enum OperatorSpec {
    Name(String),
    Omega((String, f64)),
    Full((String, Option<f64>, Option<f64>)),
}

impl OperatorSpec {
    fn resolve(&self) -> PyResult<Operator> {
        let (name, omega, r0) = match self {
            OperatorSpec::Name(n) => (n.as_str(), None, None),
            OperatorSpec::Omega((n, w)) => (n.as_str(), Some(*w), None),
            OperatorSpec::Full((n, w, r)) => (n.as_str(), *w, *r),
        };
        crate::integrals::resolve_operator(name, omega, r0)
    }
}

/// RPAx (TDHF kernel) correlation energy on a closed-shell RHF result:
/// `E = ½[E_pl(singlet) + 3 E_pl(triplet)]`, each channel's plasmon energy
/// `½(ΣΩ − tr A)` from a dense eigensolve of `(A−B)^½(A+B)(A−B)^½`
/// (`ferric_rpa::run_rpax`). `rhf` must be solved on `mol` / `basis_set`.
///
/// `auxbasis` selects the integral route of `J = (ia|jb)`, `J' = (ij|ab)`
/// and `X' = (ib|ja)`, all from one factorization: a basis set is RI
/// (`V^{-1/2}(P|pq)` in that fitting basis, the default route); `None` is
/// exact four-centre integrals (dense `nbas⁴` AO tensor, small molecules,
/// Coulomb/erf/erfc only).
///
/// `operator=` sets the interaction of every block (J, J′ and X′ alike):
/// `"coulomb"` (default), `("erf", omega)`, `("erfc", omega)`, or
/// `("terf", omega, r0)` / `("terfc", omega, r0)` (`omega=None` takes the
/// Dutoi-linked value); omega in Bohr⁻¹, r0 in Bohr. The global memory pool
/// is the budget; a run that cannot fit raises before the eigensolves.
///
/// Returns a dict: `e_corr` (None when a channel is unstable), `total_energy`
/// (None likewise), `rhf_energy`, `second_order` (`½[E2(S) + 3E2(T)]`, equal
/// to the MP2 of the same route), `mp2` (that MP2), `route` (`"ri"` or
/// `"exact"`), `stable`, `channels`
/// (one dict per channel: `channel`, `weight`, `plasmon` (None when
/// unstable), `second_order`, `min_omega_sq` (the smallest Ω²; ≤ 0 is the
/// instability), `min_eig_a_plus_b`, `min_eig_a_minus_b`, `zero_modes_a_plus_b` and
/// `zero_modes_a_minus_b` (eigenvalues within 1e-4 Eh of zero, set to zero), `max_abs_zero_mode`,
/// `zero_mode_overlap` (None unless both matrices have some), `stable`) and
/// `certificate`. An unstable channel never yields a NaN.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis, rhf, frozen_core=None, operator=None))]
pub(crate) fn run_rpax(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    rhf: PyRef<'_, PyRhfResult>,
    frozen_core: Option<FrozenCoreArg>,
    operator: Option<OperatorSpec>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let fc = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?.unwrap_or(0);
    let op = match &operator {
        Some(spec) => spec.resolve()?,
        None => Operator::coulomb(),
    };
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = auxbasis.map(|a| prepare_aux(py, &sys, a)).transpose()?;
    let scf = Arc::clone(&rhf.scf_data);
    sys.check_restricted_reference(&scf).map_err(make_err)?;
    let (ints, route, aux_label) = match &dfbs {
        Some(d) => (
            ferric_rpa::RingIntegrals::Ri(d.basis()),
            "ri",
            auxbasis.map_or(String::new(), |a| a.inner.name.clone()),
        ),
        None => (
            ferric_rpa::RingIntegrals::Exact,
            "exact",
            "exact".to_string(),
        ),
    };
    let r = py
        .detach(|| ferric_rpa::run_rpax(sys.mol(), sys.basis(), ints, op, &scf, fc, None))
        .map_err(make_err)?;
    let certificate =
        ferric_rpa::certificate::rpax_certificate(&rhf.certificate_data, &aux_label, fc, &op, &r);
    rpax_dict(py, &r, (route, "rhf_energy"), &certificate)
}

/// The dict of [`run_rpax`] and [`run_u_rpax`]: `e_corr` and `total_energy` (None when a channel
/// is unstable), the reference energy under `energy_key`, `second_order`, `mp2`, `route`,
/// `stable`, `channels` and `certificate`.
fn rpax_dict(
    py: Python<'_>,
    r: &ferric_rpa::RpaxResult,
    (route, energy_key): (&str, &str),
    certificate: &ferric_core::certificate::Certificate,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    let e_corr = r.e_corr;
    d.set_item("e_corr", e_corr)?;
    d.set_item("e_singles", r.e_singles)?;
    d.set_item("total_energy", r.total_energy())?;
    d.set_item(energy_key, r.reference_energy)?;
    d.set_item("second_order", r.second_order)?;
    d.set_item("mp2", r.mp2)?;
    d.set_item("route", route)?;
    d.set_item("stable", e_corr.is_some())?;
    let channels = pyo3::types::PyList::empty(py);
    for c in &r.channels {
        channels.append(rpax_channel_dict(py, c)?)?;
    }
    d.set_item("channels", channels)?;
    d.set_item("certificate", certificate_dict(py, certificate)?)?;
    Ok(d.unbind())
}

/// One entry of `channels` in [`rpax_dict`]: the energies of the channel and the
/// spectrum its stability was judged on.
fn rpax_channel_dict<'py>(
    py: Python<'py>,
    c: &ferric_rpa::RpaxChannel,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let cd = pyo3::types::PyDict::new(py);
    cd.set_item("channel", &c.channel)?;
    cd.set_item("weight", c.weight)?;
    cd.set_item("plasmon", c.plasmon)?;
    cd.set_item("second_order", c.second_order)?;
    cd.set_item("min_omega_sq", c.stability.min_omega_sq)?;
    cd.set_item("min_eig_a_plus_b", c.stability.min_eig_a_plus_b)?;
    cd.set_item("min_eig_a_minus_b", c.stability.min_eig_a_minus_b)?;
    cd.set_item("zero_modes_a_plus_b", c.stability.zero_modes_a_plus_b)?;
    cd.set_item("zero_modes_a_minus_b", c.stability.zero_modes_a_minus_b)?;
    cd.set_item("max_abs_zero_mode", c.stability.max_abs_zero_mode)?;
    cd.set_item("zero_mode_overlap", c.stability.zero_mode_overlap)?;
    cd.set_item("stable", c.stability.stable)?;
    Ok(cd)
}

/// Open-shell RPAx (TDHF kernel) correlation energy on a UHF reference it solves itself: the
/// sibling of [`run_rpax`], which takes a pre-solved closed-shell `RhfResult`. The plasmon
/// energies of the spin-conserving and spin-flip exchange channels, `ferric_rpa::rpax_on_uhf`
/// (RI integrals in `auxbasis`; the exact-integral route is closed-shell only). A closed-shell
/// molecule is solved as UHF.
///
/// The reference is always a converged UHF result: ROHF and Kohn-Sham orbitals are refused by
/// name (`ferric_scf::semicanonical::require_converged_uhf`), and the dense `(n_o n_v)^2`
/// channel memory is checked against the budget before the SCF. `operator=` is `run_rpax`'s.
///
/// Returns `run_rpax`'s dict with `uhf_energy` in place of `rhf_energy` and `route = "ri"`.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None, frozen_core=None, operator=None,
    k_builder=None, memory_budget_gb=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None,
    save_reference=None, read_reference=None, reference_file=None,
    read_reference_other_build=false,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_u_rpax(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    operator: Option<OperatorSpec>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_u_rpax",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    const WHO: &str = "run_u_rpax";
    // Every keyword is checked before the SCF.
    let fc = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?.unwrap_or(0);
    let op = match &operator {
        Some(spec) => spec.resolve()?,
        None => Operator::coulomb(),
    };
    let reference_file = ReferenceFile::new(
        WHO,
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    ferric_rpa::rpax_preflight_uhf(
        sys.mol(),
        ferric_scf::lindep::retained_orbitals(sys.basis()).map_err(make_err)?,
        dfbs.basis().nbasis(),
        fc,
        op,
        ferric_core::memory::resolve_budget_bytes(budget_bytes_from_gb(memory_budget_gb)),
    )
    .map_err(make_err)?;
    let (uhf, scf_config, read_from) = crate::mp2::uhf_reference(
        &sys,
        k_builder,
        memory_budget_gb,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv),
        (WHO, scf_df_guess),
        reference_file.as_ref(),
    )?;
    let r = py
        .detach(|| {
            ferric_rpa::rpax_on_uhf(&dfbs, op, &uhf, fc, budget_bytes_from_gb(memory_budget_gb))
        })
        .map_err(make_err)?;
    let certificate = ferric_rpa::certificate::rpax_certificate(
        &with_read_route(
            reference_certificate(sys.mol(), &uhf, &scf_config, &basis_set.inner),
            read_from,
        ),
        &auxbasis.inner.name,
        fc,
        &op,
        &r,
    );
    rpax_dict(py, &r, ("ri", "uhf_energy"), &certificate)
}
