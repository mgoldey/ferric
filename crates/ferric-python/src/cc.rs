//! Coupled-cluster bindings: moved verbatim from `lib.rs`.

use super::*;
use crate::frozen_core::FrozenCoreArg;
use crate::reference_file::{
    solve_reference, solve_rhf_reference, with_read_route, DriverError, ReferenceFile,
};

// ── CC (stub) ──

#[pyclass(frozen)]
#[pyo3(name = "CcResult")]
pub(crate) struct PyCcResult {
    #[pyo3(get)]
    pub(crate) correlation_energy: f64,
    #[pyo3(get)]
    pub(crate) t_correction: Option<f64>,
    /// Closed-shell CCSD's particle-particle ladder route: `"dense"` or
    /// `"ri"` (`None` for CCD). With `ladder="auto"` this says which ran.
    #[pyo3(get)]
    pub(crate) ladder_route: Option<String>,
    /// The RI ladder's `a`-block width (`None` unless `ladder_route == "ri"`).
    #[pyo3(get)]
    pub(crate) ladder_block: Option<usize>,
    /// The reference the CC ran on: `"rhf"`, or `"uhf"` for an open-shell
    /// molecule (spin-blocked UCCSD / UCCSD(T)).
    #[pyo3(get)]
    pub(crate) reference: String,
    /// Spin components of a UHF-reference run, in Hartree: `e_aa`, `e_ab`,
    /// `e_bb` (CCSD) and, for `run_ccsd_t`, `t_aaa`, `t_aab`, `t_abb`,
    /// `t_bbb` (the (T) classes by occupied spins). `None` on an RHF
    /// reference.
    #[pyo3(get)]
    pub(crate) spin_components: Option<std::collections::HashMap<String, f64>>,
    /// What an FNO truncation did (`fno_threshold=` / `fno_retained=`):
    /// `nv_full`, `nv_kept`, `retained_fraction`, `e_mp2_full`, `e_mp2_kept`,
    /// `delta_mp2` and `max_dropped_occupation`. `correlation_energy` already
    /// includes `delta_mp2`. `None` without a truncation.
    #[pyo3(get)]
    pub(crate) fno: Option<std::collections::HashMap<String, f64>>,
    /// What a local run did (`run_ccd(local="amplitude-threshold")`): the
    /// keys of `run_linlccd`'s `local` dict, with `iterations` and
    /// `e_corr_exact` (`compute_reference=True`, else `None`). `None` on a
    /// canonical run.
    #[pyo3(get)]
    pub(crate) local: Option<Py<pyo3::types::PyDict>>,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

/// Which coupled-cluster energy `run_ccsd` / `run_ccsd_t` compute.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CcLevel {
    Ccsd,
    CcsdT,
}

impl CcLevel {
    /// The Python entry point (`who` of its refusals).
    fn who(self) -> &'static str {
        match self {
            CcLevel::Ccsd => "run_ccsd",
            CcLevel::CcsdT => "run_ccsd_t",
        }
    }

    /// The certificate's method kind.
    fn kind(self) -> &'static str {
        match self {
            CcLevel::Ccsd => "ccsd",
            CcLevel::CcsdT => "ccsd(t)",
        }
    }
}

/// Spin-blocked UCCSD and, at `CcLevel::CcsdT`, UCCSD(T) on a UHF reference
/// of the open-shell `mol` (the open-shell branch of `run_ccsd` /
/// `run_ccsd_t`). Returns the result for Python, built without the GIL.
fn run_u_ccsd_inner(
    mol: Molecule,
    basis: &ferric_core::basis::BasisSet,
    aux: &ferric_core::basis::BasisSet,
    (scf_config, k_builder, scf_df_guess): (&RhfConfig, Option<&str>, Option<bool>),
    cfg: &CcConfig,
    level: CcLevel,
    reference_file: Option<&ReferenceFile>,
) -> Result<PyCcResult, DriverError> {
    let sys = PreparedSystem::new(mol, basis)?;
    let dfbs = sys.prepare_aux(aux)?;
    let scf_config = &with_k_builder(scf_config, k_builder)?;
    let mol = sys.mol();
    let df_guess = crate::scf::reference_plan(level.who(), scf_df_guess, scf_config, mol)?;
    let (uhf, read_from) = solve_reference(reference_file, &sys, scf_config, &df_guess)?;
    let cc = ferric_cc::u_ccsd::u_ccsd_on(&dfbs, &uhf, cfg)?;
    let mut comps = std::collections::HashMap::from([
        ("e_aa".to_string(), cc.e_aa),
        ("e_ab".to_string(), cc.e_ab),
        ("e_bb".to_string(), cc.e_bb),
    ]);
    let t_correction = if level == CcLevel::CcsdT {
        let t = ferric_cc::u_ccsd_t::u_ccsd_t_on(&dfbs, &uhf, &cc, cfg)?;
        comps.extend([
            ("t_aaa".to_string(), t.aaa),
            ("t_aab".to_string(), t.aab),
            ("t_abb".to_string(), t.abb),
            ("t_bbb".to_string(), t.bbb),
        ]);
        Some(t.e_t)
    } else {
        None
    };
    let reference = with_read_route(
        reference_certificate(mol, &uhf, scf_config, basis),
        read_from,
    );
    Ok(PyCcResult {
        correlation_energy: cc.correlation_energy,
        t_correction,
        ladder_route: None,
        ladder_block: None,
        reference: "uhf".into(),
        spin_components: Some(comps),
        fno: None,
        local: None,
        certificate_data: ferric_cc::certificate::u_cc_certificate(
            level.kind(),
            &reference,
            &aux.name,
            cfg,
        ),
    })
}

/// The `ladder` argument is read by closed-shell CCSD only; an explicit
/// route on an open-shell molecule is refused rather than ignored.
fn refuse_open_shell_ladder(mol: &Molecule, ladder: ferric_cc::CcsdLadder) -> PyResult<()> {
    if mol.multiplicity <= 1 {
        return Ok(());
    }
    ferric_cc::u_ccsd::check_ladder_setting(ladder).map_err(crate::errors::input_err)
}

/// `(ladder_route, ladder_block)` for the Python result.
pub(crate) fn py_ladder_route(r: &ferric_cc::CcResult) -> (Option<String>, Option<usize>) {
    use ferric_cc::ccsd_closed_shell::LadderRoute;
    match r.ladder_route {
        Some(LadderRoute::Dense) => (Some("dense".into()), None),
        Some(LadderRoute::Ri { block }) => (Some("ri".into()), Some(block)),
        None => (None, None),
    }
}

#[pymethods]
impl PyCcResult {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    fn __repr__(&self) -> String {
        match self.t_correction {
            Some(t) => format!(
                "CcResult(correlation_energy={:.10}, t_correction={:.10})",
                self.correlation_energy, t,
            ),
            None => format!(
                "CcResult(correlation_energy={:.10})",
                self.correlation_energy,
            ),
        }
    }
    fn __str__(&self) -> String {
        match self.t_correction {
            Some(t) => format!(
                "CC Correlation Energy: {:.10} Ha, (T) correction: {:.10} Ha, total corr+T: {:.10} Ha",
                self.correlation_energy, t, self.correlation_energy + t,
            ),
            None => format!(
                "CC Correlation Energy: {:.10} Ha",
                self.correlation_energy,
            ),
        }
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
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, scf_ri_k_local=None, local=None, eps=None, compute_reference=None, switch_ratio=None, fock_screen=None, lambda_boys=None, localization=None, integral_direct=None, aux_radius=None, virt_radius=None, ao_tail=None, schwarz_skip=None, gate_cal=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ccd(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    scf_ri_k_local: Option<f64>,
    local: Option<String>,
    eps: Option<f64>,
    compute_reference: Option<bool>,
    switch_ratio: Option<f64>,
    fock_screen: Option<bool>,
    lambda_boys: Option<f64>,
    localization: Option<String>,
    integral_direct: Option<bool>,
    aux_radius: Option<f64>,
    virt_radius: Option<f64>,
    ao_tail: Option<f64>,
    schwarz_skip: Option<f64>,
    gate_cal: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyCcResult> {
    LocalCcCall {
        method: LocalCc::Ccd,
        mol,
        basis_set,
        auxbasis,
        frozen_core,
        k_builder,
        memory_budget_gb,
        conv: ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv),
        scf_ri_k_local,
        scf_df_guess,
        local: ferric_cli::LocalCfg {
            scheme: local,
            eps,
            switch_ratio,
            fock_screen,
            lambda_boys,
            localization,
            reference: compute_reference,
            integral_direct,
            aux_radius,
            virt_radius,
            ao_tail,
            schwarz_skip,
            ..Default::default()
        },
        gate_cal,
    }
    .run(py)
}

/// The keywords of `run_lccsd`.
const LCCSD_KEYWORDS: [&str; 21] = [
    "k_builder",
    "gate_cal",
    "frozen_core",
    "memory_budget_gb",
    "scf_max_iter",
    "scf_energy_conv",
    "scf_density_conv",
    "scf_ri_k_local",
    "scf_df_guess",
    "local",
    "eps",
    "compute_reference",
    "switch_ratio",
    "fock_screen",
    "lambda_boys",
    "localization",
    "integral_direct",
    "aux_radius",
    "virt_radius",
    "ao_tail",
    "schwarz_skip",
];

/// Linearized CCSD (LCCSD, also CEPA(0)) of a closed-shell molecule: the CCSD
/// equations without the terms of second and higher order in the amplitudes.
///
/// Canonical by default, in the solver of `run_ccsd`. With
/// `local="amplitude-threshold"`, in localized orbitals: `eps` keeps the doubles
/// of local MP2's pattern, a single `t_i^a` is kept when `a` is in the domain of
/// the pair `(i, i)`, and `eps=0` keeps every amplitude in core; with
/// `integral_direct=True` the maps must also truncate and screen nothing. The
/// keywords are those of `run_ccd`.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, **kwargs))]
pub(crate) fn run_lccsd(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<PyCcResult> {
    let d = crate::localize::Keywords::new("run_lccsd", kwargs, &LCCSD_KEYWORDS)?;
    let k_builder: Option<String> = d.get("k_builder")?;
    let gate_cal: Option<Bound<'_, PyAny>> = d.get("gate_cal")?;
    LocalCcCall {
        method: LocalCc::Lccsd,
        mol,
        basis_set,
        auxbasis,
        frozen_core: d.get("frozen_core")?,
        k_builder: k_builder.as_deref(),
        memory_budget_gb: d.get("memory_budget_gb")?,
        conv: ScfConv::new(
            d.get("scf_max_iter")?,
            d.get("scf_energy_conv")?,
            d.get("scf_density_conv")?,
        ),
        scf_ri_k_local: d.get("scf_ri_k_local")?,
        scf_df_guess: d.get("scf_df_guess")?,
        local: ferric_cli::LocalCfg {
            scheme: d.get("local")?,
            eps: d.get("eps")?,
            reference: d.get("compute_reference")?,
            switch_ratio: d.get("switch_ratio")?,
            fock_screen: d.get("fock_screen")?,
            lambda_boys: d.get("lambda_boys")?,
            localization: d.get("localization")?,
            integral_direct: d.get("integral_direct")?,
            aux_radius: d.get("aux_radius")?,
            virt_radius: d.get("virt_radius")?,
            ao_tail: d.get("ao_tail")?,
            schwarz_skip: d.get("schwarz_skip")?,
            ..Default::default()
        },
        gate_cal: gate_cal.as_ref(),
    }
    .run(py)
}

/// A method with an amplitude-threshold local route.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalCc {
    Ccd,
    Lccsd,
}

impl LocalCc {
    fn entry(self) -> &'static str {
        match self {
            Self::Ccd => "run_ccd",
            Self::Lccsd => "run_lccsd",
        }
    }

    /// The certificate's method kind.
    fn kind(self) -> &'static str {
        match self {
            Self::Ccd => "ccd",
            Self::Lccsd => "lccsd",
        }
    }

    /// The method with every amplitude, in canonical orbitals.
    fn canonical(
        self,
        (dfbs, rhf, cfg): (&ferric_scf::PreparedAux<'_>, &ScfResult, &CcConfig),
    ) -> PyResult<ferric_cc::CcResult> {
        match self {
            Self::Ccd => ccd_on(dfbs, rhf, cfg),
            Self::Lccsd => ferric_cc::ccsd_closed_shell::lccsd_closed_shell_on(dfbs, rhf, cfg),
        }
        .map_err(make_err)
    }
}

/// The Python arguments of `run_ccd` and `run_lccsd`.
struct LocalCcCall<'a, 'py> {
    method: LocalCc,
    mol: &'a PyMolecule,
    basis_set: &'a PyBasisSet,
    auxbasis: Option<&'a PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&'a str>,
    memory_budget_gb: Option<f64>,
    conv: ScfConv,
    scf_ri_k_local: Option<f64>,
    scf_df_guess: Option<bool>,
    local: ferric_cli::LocalCfg,
    gate_cal: Option<&'a Bound<'py, PyAny>>,
}

impl LocalCcCall<'_, '_> {
    fn run(self, py: Python<'_>) -> PyResult<PyCcResult> {
        let (entry, mol, basis_set) = (self.method.entry(), self.mol, self.basis_set);
        let mut omitted_aux = None;
        let auxbasis = crate::system::correlation_aux_set(
            entry,
            self.auxbasis,
            basis_set,
            mol,
            &mut omitted_aux,
        )?;
        let scf_ri_k_local = crate::scf::parse_ri_k_local(self.scf_ri_k_local)?;
        // `frozen_core="auto"` becomes a number here, against the molecule
        // this call will run on and with its ECP applied.
        let frozen_core =
            crate::frozen_core::resolve(self.frozen_core, &mol.inner, &basis_set.inner)?;
        let _pool = crate::memory_scope::enter(self.memory_budget_gb);
        let (model, direct) = crate::mp2::local_model_and_route(entry, self.local, self.gate_cal)?;
        let sys = prepare(py, mol, basis_set)?;
        let dfbs = prepare_aux(py, &sys, auxbasis)?;
        let conv = self.conv.ri_k_local(scf_ri_k_local);
        let budget = budget_bytes_from_gb(self.memory_budget_gb);
        let (rhf_config, rhf) =
            ccd_rhf(entry, &sys, self.k_builder, budget, conv, self.scf_df_guess)?;
        let cfg = CcConfig {
            frozen_core: frozen_core.unwrap_or(0),
            memory_budget_bytes: budget,
            ..Default::default()
        };
        let reference = reference_certificate(sys.mol(), &rhf, &rhf_config, &basis_set.inner);
        let run = (&dfbs, &rhf, &cfg);
        let reference = (reference, auxbasis.inner.name.as_str());
        match &model {
            Some(m) => run_local_cc(py, self.method, (m, direct), run, reference),
            None => canonical_cc(self.method, run, reference),
        }
    }
}

/// The converged RHF reference of the Python function `entry` and the settings it ran with.
fn ccd_rhf(
    entry: &str,
    sys: &ferric_scf::PreparedSystem,
    k_builder: Option<&str>,
    budget: Option<usize>,
    conv: ScfConv,
    df_guess: Option<bool>,
) -> PyResult<(ferric_scf::rhf::RhfConfig, ScfResult)> {
    let config = rhf_config_conv(k_builder, budget, conv)?;
    let plan = crate::scf::reference_plan(entry, df_guess, &config, sys.mol())?;
    let rhf = sys
        .solve_rhf_reference(&config, &plan)
        .and_then(ScfResult::into_converged)
        .map_err(make_err)?;
    Ok((config, rhf))
}

/// The canonical branch of `run_ccd` and `run_lccsd`.
fn canonical_cc(
    method: LocalCc,
    (dfbs, rhf, cfg): (&ferric_scf::PreparedAux<'_>, &ScfResult, &CcConfig),
    (reference, aux): (ferric_core::certificate::Certificate, &str),
) -> PyResult<PyCcResult> {
    let r = method.canonical((dfbs, rhf, cfg))?;
    let (ladder_route, ladder_block) = match method {
        LocalCc::Ccd => (None, None),
        LocalCc::Lccsd => py_ladder_route(&r),
    };
    let certificate_data =
        ferric_cc::certificate::cc_certificate(method.kind(), &reference, aux, cfg, &r);
    Ok(PyCcResult {
        correlation_energy: r.correlation_energy,
        t_correction: None,
        ladder_route,
        ladder_block,
        reference: "rhf".into(),
        spin_components: None,
        fno: None,
        local: None,
        certificate_data,
    })
}

/// The amplitude-threshold branch of `run_ccd` and `run_lccsd` on `rhf`.
fn run_local_cc(
    py: Python<'_>,
    method: LocalCc,
    (m, direct): (&ferric_cli::LocalModel, crate::mp2::DirectRoute),
    (dfbs, rhf, cfg): (&ferric_scf::PreparedAux<'_>, &ScfResult, &CcConfig),
    (reference, aux): (ferric_core::certificate::Certificate, &str),
) -> PyResult<PyCcResult> {
    use ferric_cc::ccd_amplitude::{amplitude_ccd_direct_on, amplitude_ccd_on, AmplitudeCcdConfig};
    use ferric_cc::lccsd_amplitude::{amplitude_lccsd_direct_on, amplitude_lccsd_on};
    let eps = m.eps[0];
    let local_cfg = AmplitudeCcdConfig {
        eps,
        switch_ratio: m.switch_ratio,
        fock_screen: m.fock_screen,
        lambda_boys: m.lambda_boys,
        localization: m.localization,
        frozen_core: cfg.frozen_core,
        memory_budget_bytes: cfg.memory_budget_bytes,
        pair_gate_cal: direct.as_ref().and_then(|d| d.1),
        ..Default::default()
    };
    let r = match (method, &direct) {
        (LocalCc::Ccd, Some((d, _))) => amplitude_ccd_direct_on(dfbs, rhf, &local_cfg, d),
        (LocalCc::Ccd, None) => amplitude_ccd_on(dfbs, rhf, &local_cfg),
        (LocalCc::Lccsd, Some((d, _))) => amplitude_lccsd_direct_on(dfbs, rhf, &local_cfg, d),
        (LocalCc::Lccsd, None) => amplitude_lccsd_on(dfbs, rhf, &local_cfg),
    }
    .map_err(make_err)?;
    let d = crate::mp2::local_dict(py, (eps, m.maps()), r.keep_fraction, direct.is_some())?;
    d.set_item("iterations", r.iterations)?;
    d.set_item("pp_factors", r.pp_factors)?;
    if let Some(singles) = r.singles {
        d.set_item("kept_singles", singles.kept)?;
        d.set_item("t1_norm", singles.norm)?;
    }
    let exact = m.reference.then(|| method.canonical((dfbs, rhf, cfg)));
    let exact = exact.transpose()?.map(|r| r.correlation_energy);
    d.set_item("e_corr_exact", exact)?;
    let certificate_data = ferric_cc::certificate::local_cc_certificate(
        method.kind(),
        (&reference, aux),
        cfg.frozen_core,
        (eps, r.keep_fraction),
        direct.as_ref().map(|(d, _)| d),
    );
    let certificate_data =
        ferric_mp2::certificate::with_localization(certificate_data, &m.maps(), &r.lambda_boys);
    Ok(PyCcResult {
        correlation_energy: r.e_corr,
        t_correction: None,
        ladder_route: None,
        ladder_block: None,
        reference: "rhf".into(),
        spin_components: None,
        fno: None,
        local: Some(d.unbind()),
        certificate_data,
    })
}

/// The CC settings of the closed-shell entry points; an unknown `ladder` route
/// is a ValueError before any SCF runs.
fn cc_config(
    frozen_core: Option<usize>,
    memory_budget_gb: Option<f64>,
    ladder: &str,
) -> PyResult<CcConfig> {
    Ok(CcConfig {
        frozen_core: frozen_core.unwrap_or(0),
        memory_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        ladder: ferric_cc::CcsdLadder::parse_config_str(ladder)
            .map_err(crate::errors::input_err)?,
        ..Default::default()
    })
}

/// The Python arguments `run_ccsd` and `run_ccsd_t` share.
struct CcsdArgs<'a> {
    mol: &'a PyMolecule,
    basis_set: &'a PyBasisSet,
    auxbasis: &'a PyBasisSet,
    frozen_core: Option<usize>,
    k_builder: Option<&'a str>,
    memory_budget_gb: Option<f64>,
    ladder: &'a str,
    conv: ScfConv,
    reference_file: Option<ReferenceFile>,
    relativistic: Option<&'a str>,
    scf_df_guess: Option<bool>,
    fno: Option<ferric_cc::fno::FnoCriterion>,
}

/// The FNO criterion of `fno_threshold=` / `fno_retained=`: at most one, and
/// each in its range (a ValueError otherwise, before any SCF runs).
fn fno_criterion(
    threshold: Option<f64>,
    retained: Option<f64>,
) -> PyResult<Option<ferric_cc::fno::FnoCriterion>> {
    use ferric_cc::fno::FnoCriterion;
    match (threshold, retained) {
        (Some(_), Some(_)) => Err(crate::errors::input_err(
            "fno_threshold and fno_retained are exclusive",
        )),
        (Some(t), None) if !(t.is_finite() && t >= 0.0) => Err(crate::errors::input_err(format!(
            "fno_threshold must be a finite number >= 0, got {t}"
        ))),
        (None, Some(f)) if !(f.is_finite() && f > 0.0 && f <= 1.0) => Err(
            crate::errors::input_err(format!("fno_retained must be in (0, 1], got {f}")),
        ),
        (Some(t), None) => Ok(Some(FnoCriterion::Occupation(t))),
        (None, Some(f)) => Ok(Some(FnoCriterion::Retained(f))),
        (None, None) => Ok(None),
    }
}

/// `run_ccsd` / `run_ccsd_t`: UCCSD(/T) for an open-shell molecule, else the
/// spin-adapted closed-shell CCSD and, at `CcLevel::CcsdT`, its (T).
fn run_ccsd_level(py: Python<'_>, a: CcsdArgs<'_>, level: CcLevel) -> PyResult<PyCcResult> {
    let raw_mol = a.mol.inner.clone();
    let ebasis = a.basis_set.inner.clone();
    let eaux = a.auxbasis.inner.clone();
    let cfg = cc_config(a.frozen_core, a.memory_budget_gb, a.ladder)?;
    refuse_open_shell_ladder(&raw_mol, cfg.ladder)?;
    if a.fno.is_some() && raw_mol.multiplicity > 1 {
        return Err(crate::errors::input_err(
            "fno_threshold / fno_retained apply to closed-shell CCSD and CCSD(T) only; an \
             open-shell molecule runs spin-blocked UCCSD",
        ));
    }
    let fno_criterion = a.fno;
    // `k_builder` is parsed in the closures, after the system and fitting
    // basis are prepared: where the SCF refused an unknown spelling.
    let mut rhf_config = rhf_config_conv(None, budget_bytes_from_gb(a.memory_budget_gb), a.conv)?;
    rhf_config.relativistic = crate::scf::parse_relativistic(a.relativistic)?;
    let k_builder = a.k_builder;
    let reference_file = a.reference_file.as_ref();
    let scf_df_guess = a.scf_df_guess;
    if raw_mol.multiplicity > 1 {
        return py
            .detach(|| {
                run_u_ccsd_inner(
                    raw_mol,
                    &ebasis,
                    &eaux,
                    (&rhf_config, k_builder, scf_df_guess),
                    &cfg,
                    level,
                    reference_file,
                )
            })
            .map_err(PyErr::from);
    }
    // Release the GIL for the SCF + CCSD (+ (T)) compute. All captured values
    // are owned clones/locals built above, so nothing Python-borrowed crosses
    // the closure boundary.
    //
    // A closed-shell molecule reaches here, and `solve_rhf` yields a
    // restricted reference, so both halves take the spin-adapted path
    // unconditionally: `ccsd_closed_shell` for the amplitudes and
    // `ccsd_t_closed_shell` for the triples, over spatial orbitals (no/nv)
    // rather than spin orbitals (2no/2nv), so the O(N^6) VVVV block is 16x
    // smaller. The amplitudes flow straight through — no
    // `expand_amplitudes_to_spin_orbital` round-trip, since the spin-adapted
    // (T) consumes the spatial convention natively (and hard-rejects
    // spin-orbital amplitudes with a typed error).
    //
    // Measured on water/aug-cc-pVDZ: CCSD 24.6 s -> 1.10 s (22x), peak RSS
    // 1.82 GB -> 0.48 GB; (T) 1.87 -> 0.14 s. The two (T) implementations
    // agree to 1.9e-16 when fed identical amplitudes, and to 7.8e-10..6.9e-7
    // against PySCF's `ccsd_t()` — inside the ~5e-6 Ha RI floor.
    let (r, t_correction, certificate_data, fno) = py
        .detach(|| -> Result<_, DriverError> {
            let sys = PreparedSystem::new(raw_mol, &ebasis)?;
            let aux = sys.prepare_aux(&eaux)?;
            let rhf_config = with_k_builder(&rhf_config, k_builder)?;
            let df_guess =
                crate::scf::reference_plan(level.who(), scf_df_guess, &rhf_config, sys.mol())?;
            let (rhf, read_from) = solve_reference(reference_file, &sys, &rhf_config, &df_guess)?;
            let mol = sys.mol();
            let fno = fno_criterion
                .map(|criterion| {
                    ferric_cc::fno::fno_reference(
                        &aux,
                        &rhf,
                        &cfg,
                        &ferric_cc::fno::FnoConfig { criterion },
                    )
                })
                .transpose()?;
            let cc_ref = fno.as_ref().map_or(&rhf, |f| &f.reference);
            let r = ccsd_closed_shell_on(&aux, cc_ref, &cfg)?;
            let e_t = match level {
                CcLevel::Ccsd => None,
                CcLevel::CcsdT => Some(ccsd_t_closed_shell_on(&aux, cc_ref, &r, &cfg)?),
            };
            let reference = with_read_route(
                reference_certificate(mol, &rhf, &rhf_config, &ebasis),
                read_from,
            );
            let certificate = ferric_cc::certificate::cc_certificate_fno(
                level.kind(),
                &reference,
                &eaux.name,
                &cfg,
                &r,
                fno.as_ref(),
            );
            let certificate_data = match level {
                CcLevel::Ccsd if fno.is_some() => certificate,
                CcLevel::Ccsd => ferric_core::certificate::with_anchor_envelope(
                    certificate,
                    "CCSD",
                    mol,
                    &ebasis,
                    Some(&eaux),
                ),
                // `run_ccsd_t` has never carried the anchor envelope.
                CcLevel::CcsdT => certificate,
            };
            Ok((r, e_t, certificate_data, fno))
        })
        .map_err(PyErr::from)?;
    let (ladder_route, ladder_block) = py_ladder_route(&r);
    let delta_mp2 = fno.as_ref().map_or(0.0, |f| f.delta_mp2);
    let fno_info = fno.as_ref().map(|f| {
        std::collections::HashMap::from([
            ("nv_full".to_string(), f.nv_full as f64),
            ("nv_kept".to_string(), f.nv_kept as f64),
            ("retained_fraction".to_string(), f.retained_fraction),
            ("e_mp2_full".to_string(), f.e_mp2_full),
            ("e_mp2_kept".to_string(), f.e_mp2_kept),
            ("delta_mp2".to_string(), f.delta_mp2),
            (
                "max_dropped_occupation".to_string(),
                f.max_dropped_occupation,
            ),
        ])
    });
    Ok(PyCcResult {
        correlation_energy: r.correlation_energy + delta_mp2,
        t_correction,
        ladder_route,
        ladder_block,
        reference: "rhf".into(),
        spin_components: None,
        fno: fno_info,
        local: None,
        certificate_data,
    })
}

/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` (`run_uhf` for an open-shell molecule) solves.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
///
/// `save_reference` / `read_reference` / `read_reference_other_build`: write the
/// converged reference SCF to a file, or read one in place of the solve
/// (`crate::reference_file`; the files `run_rimp2` writes and reads too).
///
/// `fno_threshold` / `fno_retained` (closed shell only, at most one): truncate the virtual
/// space to frozen natural orbitals of the MP2 density and add back the ΔMP2 correction
/// (`ferric_cc::fno`); `correlation_energy` includes it, `CcResult.fno` reports it.
///
/// `relativistic="x2c1e"` (default None, nonrelativistic): the reference SCF
/// uses the spin-free X2C-1e core Hamiltonian, as in `run_rhf`, and the
/// correlation energy is evaluated on its orbitals (the CLI's
/// `[scf] relativistic` for this kind). Energies only; an ECP atom raises.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, frozen_core=None, k_builder=None, memory_budget_gb=None, ladder="auto", scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, save_reference=None, read_reference=None, read_reference_other_build=false, relativistic=None, scf_df_guess=None, fno_threshold=None, fno_retained=None, reference_file=None, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ccsd(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    ladder: &str,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    read_reference_other_build: bool,
    relativistic: Option<&str>,
    scf_df_guess: Option<bool>,
    fno_threshold: Option<f64>,
    fno_retained: Option<f64>,
    reference_file: Option<String>,
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyCcResult> {
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set("run_ccsd", auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let conv =
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local);
    let reference_file = ReferenceFile::new(
        "run_ccsd",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let args = CcsdArgs {
        mol,
        basis_set,
        auxbasis,
        frozen_core,
        k_builder,
        memory_budget_gb,
        ladder,
        conv,
        reference_file,
        relativistic,
        scf_df_guess,
        fno: fno_criterion(fno_threshold, fno_retained)?,
    };
    run_ccsd_level(py, args, CcLevel::Ccsd)
}

/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` (`run_uhf` for an open-shell molecule) solves.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
///
/// `save_reference` / `read_reference` / `read_reference_other_build`: write the
/// converged reference SCF to a file, or read one in place of the solve
/// (`crate::reference_file`; the files `run_rimp2` writes and reads too).
///
/// `fno_threshold` / `fno_retained` (closed shell only, at most one): truncate the virtual
/// space to frozen natural orbitals of the MP2 density and add back the ΔMP2 correction
/// (`ferric_cc::fno`); `correlation_energy` includes it, `CcResult.fno` reports it.
///
/// `relativistic="x2c1e"` (default None, nonrelativistic): the reference SCF
/// uses the spin-free X2C-1e core Hamiltonian, as in `run_rhf`, and the
/// correlation energy is evaluated on its orbitals (the CLI's
/// `[scf] relativistic` for this kind). Energies only; an ECP atom raises.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, frozen_core=None, k_builder=None, memory_budget_gb=None, ladder="auto", scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, save_reference=None, read_reference=None, read_reference_other_build=false, relativistic=None, scf_df_guess=None, fno_threshold=None, fno_retained=None, reference_file=None, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ccsd_t(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    ladder: &str,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    read_reference_other_build: bool,
    relativistic: Option<&str>,
    scf_df_guess: Option<bool>,
    fno_threshold: Option<f64>,
    fno_retained: Option<f64>,
    reference_file: Option<String>,
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyCcResult> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_ccsd_t",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let conv =
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local);
    let reference_file = ReferenceFile::new(
        "run_ccsd_t",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let args = CcsdArgs {
        mol,
        basis_set,
        auxbasis,
        frozen_core,
        k_builder,
        memory_budget_gb,
        ladder,
        conv,
        reference_file,
        relativistic,
        scf_df_guess,
        fno: fno_criterion(fno_threshold, fno_retained)?,
    };
    run_ccsd_level(py, args, CcLevel::CcsdT)
}

#[pyclass(frozen)]
#[pyo3(name = "EomCcsdResult")]
pub(crate) struct PyEomCcsdResult {
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    #[pyo3(get)]
    pub(crate) ccsd_correlation_energy: f64,
    #[pyo3(get)]
    pub(crate) iterations: usize,
    #[pyo3(get)]
    pub(crate) products: usize,
    #[pyo3(get)]
    pub(crate) ladder_route: String,
    pub(crate) inner: ferric_cc::eom_ccsd::EomCcsdResult,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

#[pymethods]
impl PyEomCcsdResult {
    /// Validation certificate (see `RhfResult.certificate`), capability
    /// `"eom-ccsd"`.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    /// Singlet excitation energies ω (Hartree), ascending.
    #[getter]
    fn excitation_energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.excitation_energies)
    }
    /// Davidson residual norm of each root.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.residuals)
    }
    /// Singles weight `2|r1|^2 / |R|^2` of each root (spin-orbital norm).
    #[getter]
    fn singles_weight<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.singles_weight)
    }
    /// Length-gauge oscillator strength of each root,
    /// `(2/3) w <0|r|n> . <n|r|0>`; None unless `properties=True`.
    #[getter]
    fn oscillator_strengths<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        let props = self.inner.properties.as_ref()?;
        Some(PyArray1::from_slice(py, &props.oscillator_strengths))
    }
    /// `<0|r|n>` per root (a.u., origin at 0): the Lambda ground state bra
    /// and the excited ket. None unless `properties=True`.
    #[getter]
    fn transition_dipoles(&self) -> Option<Vec<[f64; 3]>> {
        let props = self.inner.properties.as_ref()?;
        Some(props.transition_dipoles.clone())
    }
    /// `<n|r|0>` per root (a.u.): the left excited bra and the ground ket.
    /// Differs from `transition_dipoles`, since EOM-CCSD is not Hermitian.
    #[getter]
    fn transition_dipoles_left(&self) -> Option<Vec<[f64; 3]>> {
        let props = self.inner.properties.as_ref()?;
        Some(props.transition_dipoles_left.clone())
    }
    /// Unrelaxed CCSD dipole of the ground state (a.u., nuclear plus
    /// electronic). None unless `properties=True`.
    #[getter]
    fn ground_state_dipole(&self) -> Option<[f64; 3]> {
        Some(self.inner.properties.as_ref()?.ground_state_dipole)
    }
    /// Singles part `l1[i, a]` of root `k`'s left eigenvector, normalised to
    /// `sum(l1 * r1) + sum(l2 * r2) = 1`. Needs `properties=True`.
    fn l1<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let l = self.left(k, |p| p.l1.get(k))?;
        Ok(PyArray2::from_array(py, l))
    }
    /// Doubles part `l2[i, j, a, b]` of root `k`'s left eigenvector.
    fn l2<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, numpy::PyArray4<f64>>> {
        let l = self.left(k, |p| p.l2.get(k))?;
        Ok(numpy::PyArray4::from_array(py, l))
    }
    /// Singles part `r1[i, a]` of root `k`'s right eigenvector.
    fn r1<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let r = self.inner.r1.get(k).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("root {k} out of range"))
        })?;
        Ok(PyArray2::from_array(py, r))
    }
    /// Doubles part `r2[i, j, a, b]` (alpha-beta amplitude) of root `k`.
    fn r2<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, numpy::PyArray4<f64>>> {
        let r = self.inner.r2.get(k).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("root {k} out of range"))
        })?;
        Ok(numpy::PyArray4::from_array(py, r))
    }
    fn __repr__(&self) -> String {
        let lowest = self
            .inner
            .excitation_energies
            .first()
            .map_or(0.0, |w| w * 27.211_386_245_988);
        format!(
            "EomCcsdResult(n_roots={}, lowest={lowest:.4} eV)",
            self.inner.excitation_energies.len()
        )
    }
}

impl PyEomCcsdResult {
    /// A left vector of root `k`, or the reason there is none.
    fn left<'a, T>(
        &'a self,
        k: usize,
        get: impl FnOnce(&'a ferric_cc::eom_ccsd_props::EomCcsdProperties) -> Option<&'a T>,
    ) -> PyResult<&'a T> {
        let props = self.inner.properties.as_ref().ok_or_else(|| {
            crate::errors::input_err("left eigenvectors need run_eom_ccsd(properties=True)")
        })?;
        get(props).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("root {k} out of range"))
        })
    }
}

/// EE-EOM-CCSD singlet excitation energies on an RHF reference.
///
///     Spin-adapted CCSD (amplitudes converged to |dE| < 1e-10), then the lowest
///     ``n_roots`` right eigenpairs of the similarity-transformed Hamiltonian on
///     the singlet singles+doubles space by a non-symmetric Davidson stopping at
///     residual ``conv_tol`` (the energy error is first order in it). An
///     unconverged root raises. ``ladder`` is the CCSD ladder route as in
///     ``run_ccsd``; the EOM products take the dense nv^4 ladder when its memory
///     plan fits and an RI-panel one otherwise.
///
///     ``properties=True`` also solves the CCSD Lambda equations and the left
///     eigenvectors (about as much work again as the energies) and fills
///     ``oscillator_strengths``, ``transition_dipoles``,
///     ``transition_dipoles_left`` and ``ground_state_dipole``. Four roots
///     beyond ``n_roots`` are solved, so that a degenerate set is complete.
///
///     With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
///     the one `run_rhf` solves.
///     `frozen_core` counts orbitals of the valence occupied space, after the ECP has
///     removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, n_roots=5, conv_tol=1e-6, max_iter=100, max_space=None, frozen_core=None, k_builder=None, memory_budget_gb=None, ladder="auto", scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None, properties=false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_eom_ccsd(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    n_roots: usize,
    conv_tol: f64,
    max_iter: usize,
    max_space: Option<usize>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    ladder: &str,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    scf_ri_k_local: Option<f64>,
    properties: bool,
) -> PyResult<PyEomCcsdResult> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_eom_ccsd",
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
        "run_eom_ccsd",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    if n_roots == 0 || max_iter == 0 || !(conv_tol.is_finite() && conv_tol > 0.0) {
        return Err(crate::errors::input_err(
            "run_eom_ccsd: n_roots and max_iter must be at least 1 and conv_tol positive",
        ));
    }
    let raw_mol = mol.inner.clone();
    let ebasis = basis_set.inner.clone();
    let eaux = auxbasis.inner.clone();
    let budget = budget_bytes_from_gb(memory_budget_gb);
    // `k_builder` is parsed in the closure, after the system and fitting
    // basis are prepared: where the SCF refused an unknown spelling.
    let rhf_config = rhf_config_conv(
        None,
        budget,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    let cfg = CcConfig {
        energy_conv: ferric_cc::eom_ccsd::EOM_CCSD_ENERGY_CONV,
        ..cc_config(frozen_core, memory_budget_gb, ladder)?
    };
    let eom_cfg = ferric_cc::eom_ccsd::EomCcsdConfig {
        n_roots,
        conv_tol,
        max_iter,
        max_space,
        memory_budget_bytes: budget,
        properties,
    };
    let (rhf_energy, cc, eom, reference) = py
        .detach(|| -> Result<_, DriverError> {
            let sys = PreparedSystem::new(raw_mol, &ebasis)?;
            let dfbs = sys.prepare_aux(&eaux)?;
            let rhf_config = with_k_builder(&rhf_config, k_builder)?;
            let df_guess =
                crate::scf::reference_plan("run_eom_ccsd", scf_df_guess, &rhf_config, sys.mol())?;
            let (rhf, read_from) = solve_rhf_reference(
                reference_file.as_ref(),
                "run_eom_ccsd",
                &sys,
                &rhf_config,
                &df_guess,
            )?;
            let mol = sys.mol();
            let cc = ccsd_closed_shell_on(&dfbs, &rhf, &cfg)?;
            let eom = ferric_cc::eom_ccsd::eom_ccsd_singlets_on(
                &dfbs,
                &rhf,
                &cc,
                cfg.frozen_core,
                &eom_cfg,
            )?;
            let reference = with_read_route(
                reference_certificate(mol, &rhf, &rhf_config, &ebasis),
                read_from,
            );
            Ok((rhf.energy, cc, eom, reference))
        })
        .map_err(PyErr::from)?;
    let ladder_route = match eom.ladder_route {
        ferric_cc::ccsd_closed_shell::LadderRoute::Dense => "dense".to_string(),
        ferric_cc::ccsd_closed_shell::LadderRoute::Ri { .. } => "ri".to_string(),
    };
    let certificate_data =
        ferric_cc::eom_ccsd::eom_ccsd_certificate(&reference, &eaux.name, cfg.frozen_core, &eom);
    Ok(PyEomCcsdResult {
        rhf_energy,
        ccsd_correlation_energy: cc.correlation_energy,
        iterations: eom.iterations,
        products: eom.products,
        ladder_route,
        inner: eom,
        certificate_data,
    })
}

#[pyclass(frozen)]
#[pyo3(name = "Adc2Result")]
pub(crate) struct PyAdc2Result {
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    #[pyo3(get)]
    pub(crate) mp2_correlation_energy: f64,
    #[pyo3(get)]
    pub(crate) products: usize,
    pub(crate) inner: ferric_cc::adc2::Adc2Result,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

#[pymethods]
impl PyAdc2Result {
    /// Validation certificate (see `RhfResult.certificate`), capability
    /// `"adc2"`.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    /// Singlet excitation energies ω (Hartree), ascending.
    #[getter]
    fn excitation_energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.excitation_energies)
    }
    /// Eigenvalues at or below zero (Hartree) left out of the energies, at the
    /// lowest root's ω.
    #[getter]
    fn nonpositive_roots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.nonpositive_roots)
    }
    /// Davidson residual norm of each root at its converged ω.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.residuals)
    }
    /// Singles weight of each root (spin-orbital norm), `1/(1 − θ')`.
    #[getter]
    fn singles_weight<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.singles_weight)
    }
    /// Newton iterations each root took.
    #[getter]
    fn newton_iterations(&self) -> Vec<usize> {
        self.inner.newton_iterations.clone()
    }
    /// Singles part `x[i, a]` of root `k`'s eigenvector
    /// (`2|x|^2` = the root's singles weight).
    fn x1<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let r = self.inner.singles.get(k).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("root {k} out of range"))
        })?;
        Ok(PyArray2::from_array(py, r))
    }
    fn __repr__(&self) -> String {
        let lowest = self
            .inner
            .excitation_energies
            .first()
            .map_or(0.0, |w| w * 27.211_386_245_988);
        format!(
            "Adc2Result(n_roots={}, lowest={lowest:.4} eV)",
            self.inner.excitation_energies.len()
        )
    }
}

/// CC2 ground-state energy of a closed-shell RHF reference.
///
///     Keeps the CCSD singles equation and takes the doubles to first order in
///     the integrals dressed by the singles (Christiansen, Koch and Jørgensen,
///     Chem. Phys. Lett. 243, 409 (1995)), with RI integrals from
///     ``auxbasis``. Each iteration costs ``O(no^2 nv^2 naux)``, as RI-MP2
///     does; the doubles are formed a block at a time and never stored. The
///     singles are converged to 1e-8 and the energy to 1e-9 Hartree. Closed
///     shell only; no gradient and no excitation energies (see `run_adc2`).
///
///     With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
///     the one `run_rhf` solves.
///     `frozen_core` counts orbitals of the valence occupied space, after the ECP has
///     removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cc2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyCc2Result> {
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set("run_cc2", auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let raw_mol = mol.inner.clone();
    let ebasis = basis_set.inner.clone();
    let eaux = auxbasis.inner.clone();
    let rhf_config = rhf_config_conv(
        None,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    let cfg = cc_config(frozen_core, memory_budget_gb, "auto")?;
    let (rhf_energy, inner, certificate_data) = py
        .detach(|| -> Result<_, DriverError> {
            let sys = PreparedSystem::new(raw_mol, &ebasis)?;
            let dfbs = sys.prepare_aux(&eaux)?;
            let rhf_config = with_k_builder(&rhf_config, k_builder)?;
            let df_guess =
                crate::scf::reference_plan("run_cc2", scf_df_guess, &rhf_config, sys.mol())?;
            let nmo = ferric_scf::lindep::retained_orbitals(sys.basis())?;
            ferric_cc::cc2::cc2_preflight(&dfbs, nmo, &cfg)?;
            let rhf = sys
                .solve_rhf_reference(&rhf_config, &df_guess)?
                .into_converged()?;
            let r = ferric_cc::cc2::cc2_on(&dfbs, &rhf, &cfg)?;
            let reference = reference_certificate(sys.mol(), &rhf, &rhf_config, &ebasis);
            let certificate =
                ferric_cc::cc2::cc2_certificate(&reference, &eaux.name, cfg.frozen_core);
            Ok((rhf.energy, r, certificate))
        })
        .map_err(PyErr::from)?;
    Ok(PyCc2Result {
        rhf_energy,
        inner,
        certificate_data,
    })
}

#[pyclass(frozen)]
#[pyo3(name = "Cc2Result")]
pub(crate) struct PyCc2Result {
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    pub(crate) inner: ferric_cc::cc2::Cc2Result,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

#[pymethods]
impl PyCc2Result {
    /// Validation certificate (see `RhfResult.certificate`), capability
    /// `"cc2"`.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    /// CC2 correlation energy (Hartree).
    #[getter]
    fn correlation_energy(&self) -> f64 {
        self.inner.correlation_energy
    }
    /// RI-MP2 correlation energy of the same integrals (Hartree).
    #[getter]
    fn mp2_correlation_energy(&self) -> f64 {
        self.inner.mp2_correlation_energy
    }
    /// `rhf_energy + correlation_energy` (Hartree).
    #[getter]
    fn total_energy(&self) -> f64 {
        self.rhf_energy + self.inner.correlation_energy
    }
    /// Iterations the singles took.
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }
    /// Singles amplitudes `t1[i, a]` (active occupied x virtual).
    #[getter]
    fn t1<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_array(py, &self.inner.t1)
    }
}

/// Strict ADC(2) singlet excitation energies on an RHF reference.
///
///     Second-order algebraic diagrammatic construction of the polarization
///     propagator, spin-adapted, with RI integrals from ``auxbasis``. The
///     doubles block is diagonal, so the doubles are folded into a
///     frequency-dependent singles matrix and each root is found by Newton
///     iteration on its eigenvalue (symmetric Davidson inside, stopping at
///     residual ``conv_tol``; Newton stops at ``|θ − ω| < omega_tol``). Cost
///     per product is ``O(no^2 nv^2 naux)``, the RI-CC2 scaling; no doubles
///     vector is stored between products. No oscillator strengths, no
///     triplets, no ADC(2)-x or ADC(3). An unconverged root raises.
///
///     With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
///     the one `run_rhf` solves.
///     `frozen_core` counts orbitals of the valence occupied space, after the ECP has
///     removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, n_roots=5, conv_tol=1e-6, omega_tol=1e-8, max_iter=100, max_newton=30, max_space=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_adc2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    n_roots: usize,
    conv_tol: f64,
    omega_tol: f64,
    max_iter: usize,
    max_newton: usize,
    max_space: Option<usize>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyAdc2Result> {
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set("run_adc2", auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    if n_roots == 0
        || max_iter == 0
        || max_newton == 0
        || !(conv_tol.is_finite() && conv_tol > 0.0)
        || !(omega_tol.is_finite() && omega_tol > 0.0)
    {
        return Err(crate::errors::input_err(
            "run_adc2: n_roots, max_iter and max_newton must be at least 1 and conv_tol, omega_tol positive",
        ));
    }
    let raw_mol = mol.inner.clone();
    let ebasis = basis_set.inner.clone();
    let eaux = auxbasis.inner.clone();
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let rhf_config = rhf_config_conv(
        None,
        budget,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    let frozen = frozen_core.unwrap_or(0);
    let adc_cfg = ferric_cc::adc2::Adc2Config {
        n_roots,
        conv_tol,
        omega_tol,
        max_iter,
        max_newton,
        max_space,
        memory_budget_bytes: budget,
    };
    let (rhf_energy, adc, reference) = py
        .detach(|| -> Result<_, DriverError> {
            let sys = PreparedSystem::new(raw_mol, &ebasis)?;
            let dfbs = sys.prepare_aux(&eaux)?;
            let rhf_config = with_k_builder(&rhf_config, k_builder)?;
            let df_guess =
                crate::scf::reference_plan("run_adc2", scf_df_guess, &rhf_config, sys.mol())?;
            let rhf = sys
                .solve_rhf_reference(&rhf_config, &df_guess)?
                .into_converged()?;
            let mol = sys.mol();
            let adc = ferric_cc::adc2::adc2_singlets_on(&dfbs, &rhf, frozen, &adc_cfg)?;
            let reference = reference_certificate(mol, &rhf, &rhf_config, &ebasis);
            Ok((rhf.energy, adc, reference))
        })
        .map_err(PyErr::from)?;
    let certificate_data = ferric_cc::adc2::adc2_certificate(&reference, &eaux.name, frozen, &adc);
    Ok(PyAdc2Result {
        rhf_energy,
        mp2_correlation_energy: adc.mp2_correlation_energy,
        products: adc.products,
        inner: adc,
        certificate_data,
    })
}

#[pyclass(frozen)]
#[pyo3(name = "Adc3Result")]
pub(crate) struct PyAdc3Result {
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    #[pyo3(get)]
    pub(crate) mp2_correlation_energy: f64,
    #[pyo3(get)]
    pub(crate) products: usize,
    #[pyo3(get)]
    pub(crate) iterations: usize,
    pub(crate) inner: ferric_cc::adc3::Adc3Result,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

#[pymethods]
impl PyAdc3Result {
    /// Validation certificate (see `RhfResult.certificate`), capability
    /// `"adc3"`.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    /// Singlet excitation energies ω (Hartree), ascending.
    #[getter]
    fn excitation_energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.excitation_energies)
    }
    /// Final Davidson residual norm of each root.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.residuals)
    }
    /// Singles weight of each root, `|x|^2` of the eigenvector normalized
    /// to `|x|^2 + <y, (1 - P_ab / 2) y> = 1` (PySCF's convention).
    #[getter]
    fn singles_weight<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.singles_weight)
    }
    /// Singles part `x[i, a]` of root `k`'s eigenvector (`|x|^2` = the
    /// root's singles weight).
    fn x1<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let r = self.inner.singles.get(k).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("root {k} out of range"))
        })?;
        Ok(PyArray2::from_array(py, r))
    }
    fn __repr__(&self) -> String {
        let lowest = self
            .inner
            .excitation_energies
            .first()
            .map_or(0.0, |w| w * 27.211_386_245_988);
        format!(
            "Adc3Result(n_roots={}, lowest={lowest:.4} eV)",
            self.inner.excitation_energies.len()
        )
    }
}

/// Strict ADC(3) singlet excitation energies on an RHF reference.
///
///     Third-order algebraic diagrammatic construction of the polarization
///     propagator, spin-adapted closed-shell form (PySCF ``radc_ee``), with
///     every integral from one RI factorization over ``auxbasis``, held
///     densely (``vvvv`` included). The singles block is third order and
///     built once; the singles-doubles coupling (second order) and the
///     doubles block (first order, with the ``vvvv`` ladder) are applied to
///     each trial vector, and the non-symmetric Davidson of EOM-CCSD finds
///     the roots (stopping at residual ``conv_tol``; the eigenvalue error is
///     first order in it). Cost and memory are EOM-CCSD's: ``O(no^2 nv^4)``
///     per product and ``nv^4`` for ``vvvv``. No oscillator strengths, no
///     triplets. An unconverged root raises.
///     ``n_roots`` may be as large as the number of singlet singles and doubles;
///     roots with a small ``singles_weight`` are double excitations, which are
///     treated to first order only.
///
///     With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
///     the one `run_rhf` solves.
///     `frozen_core` counts orbitals of the valence occupied space, after the ECP has
///     removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, n_roots=5, conv_tol=1e-6, max_iter=100, max_space=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_adc3(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    n_roots: usize,
    conv_tol: f64,
    max_iter: usize,
    max_space: Option<usize>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
) -> PyResult<PyAdc3Result> {
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set("run_adc3", auxbasis, basis_set, mol, &mut omitted_aux)?;
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    if n_roots == 0 || max_iter == 0 || !(conv_tol.is_finite() && conv_tol > 0.0) {
        return Err(crate::errors::input_err(
            "run_adc3: n_roots and max_iter must be at least 1 and conv_tol positive",
        ));
    }
    let raw_mol = mol.inner.clone();
    let ebasis = basis_set.inner.clone();
    let eaux = auxbasis.inner.clone();
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let rhf_config = rhf_config_conv(
        None,
        budget,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv),
    )?;
    let frozen = frozen_core.unwrap_or(0);
    let adc_cfg = ferric_cc::adc3::Adc3Config {
        n_roots,
        conv_tol,
        max_iter,
        max_space,
        memory_budget_bytes: budget,
    };
    let (rhf_energy, adc, reference) = py
        .detach(|| -> Result<_, DriverError> {
            let sys = PreparedSystem::new(raw_mol, &ebasis)?;
            let dfbs = sys.prepare_aux(&eaux)?;
            let rhf_config = with_k_builder(&rhf_config, k_builder)?;
            let df_guess =
                crate::scf::reference_plan("run_adc3", scf_df_guess, &rhf_config, sys.mol())?;
            let rhf = sys
                .solve_rhf_reference(&rhf_config, &df_guess)?
                .into_converged()?;
            let mol = sys.mol();
            let adc = ferric_cc::adc3::adc3_singlets_on(&dfbs, &rhf, frozen, &adc_cfg)?;
            let reference = reference_certificate(mol, &rhf, &rhf_config, &ebasis);
            Ok((rhf.energy, adc, reference))
        })
        .map_err(PyErr::from)?;
    let certificate_data = ferric_cc::adc3::adc3_certificate(&reference, &eaux.name, frozen);
    Ok(PyAdc3Result {
        rhf_energy,
        mp2_correlation_energy: adc.mp2_correlation_energy,
        products: adc.products,
        iterations: adc.iterations,
        inner: adc,
        certificate_data,
    })
}

/// Register `run_lccsd`.
pub(crate) fn register_lccsd(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_lccsd, m)?)
}

/// Register the closed-shell CC entry points (`run_ccd`, `run_ccsd`,
/// `run_ccsd_t`, `run_eom_ccsd`, `run_cc2`, `run_adc2`, `run_adc3`) and their result classes.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCcResult>()?;
    m.add_class::<PyEomCcsdResult>()?;
    m.add_class::<PyCc2Result>()?;
    m.add_class::<PyAdc2Result>()?;
    m.add_class::<PyAdc3Result>()?;
    m.add_function(wrap_pyfunction!(run_ccd, m)?)?;
    m.add_function(wrap_pyfunction!(run_ccsd, m)?)?;
    m.add_function(wrap_pyfunction!(run_ccsd_t, m)?)?;
    m.add_function(wrap_pyfunction!(run_eom_ccsd, m)?)?;
    m.add_function(wrap_pyfunction!(run_cc2, m)?)?;
    m.add_function(wrap_pyfunction!(run_adc2, m)?)?;
    m.add_function(wrap_pyfunction!(run_adc3, m)?)
}
