//! MP2-family bindings: moved verbatim from `lib.rs`.

use super::*;
use crate::frozen_core::FrozenCoreArg;
use crate::reference_file::{
    solve_open_shell_reference, solve_reference, solve_rhf_reference, with_read_route, DriverError,
    ReferenceFile,
};

// ── RI-MP2 ──

/// Result of a `run_rimp2` calculation.
#[pyclass(frozen)]
#[pyo3(name = "RiMp2Result")]
pub(crate) struct PyRiMp2Result {
    /// Reference + MP2 correlation energy, Hartree.
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    /// The converged reference SCF energy alone, Hartree: RHF for a
    /// closed-shell molecule, UHF for an open-shell one (see `reference`).
    /// The name is kept for compatibility.
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    /// MP2 correlation energy alone (always negative), Hartree: the doubles.
    #[pyo3(get)]
    pub(crate) mp2_corr: f64,
    /// Singles energy of a ROHF reference (Hartree, part of `total_energy`);
    /// `None` for an RHF or UHF one.
    #[pyo3(get)]
    pub(crate) e_singles: Option<f64>,
    /// The SCF reference the correlation was built on: "RHF" (closed-shell
    /// RI-MP2), "UHF" (unrestricted RI-MP2 for multiplicity > 1) or "ROHF"
    /// (`run_rimp2(reference="rohf")`).
    #[pyo3(get)]
    pub(crate) reference: String,
    /// The local model: `None` for the exact RI-MP2, else a dict with
    /// `scheme`, `eps`, `keep_fraction`, `pair_fraction`, `integral_direct`,
    /// `e_corr_canonical_ri` (the exact reference, or `None` unless
    /// `compute_reference=True`), the solver counters, and the model
    /// certificate (`ferric_mp2::lmp2_certificate`: maps, precision, CG
    /// state, validation grade, eps trust line, warnings, build stamp).
    /// Read through the `local` getter.
    pub(crate) local: Option<Py<pyo3::types::PyDict>>,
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
    /// Precision provenance of the correlation energy and of the reference
    /// SCF; read through the `precision` / `scf_precision` getters.
    pub(crate) precision_rec: ferric_core::gpu::provenance::PrecisionRecord,
    pub(crate) scf_precision_rec: ferric_core::gpu::provenance::PrecisionRecord,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
    /// `dE_total/dR` (natoms x 3, Hartree/Bohr) when solved with `with_gradient=True`.
    pub(crate) gradient_data: Option<Array2<f64>>,
    /// The MP2-F12 correction to the correlation energy, Hartree, when
    /// `run_rimp2` was given `f12_cabs` (doubles plus CABS singles; it is
    /// included in `total_energy`); `None` otherwise.
    #[pyo3(get)]
    pub(crate) f12_correction: Option<f64>,
    /// The F12 doubles part of `f12_correction`.
    #[pyo3(get)]
    pub(crate) f12_doubles: Option<f64>,
    /// The CABS singles part of `f12_correction`.
    #[pyo3(get)]
    pub(crate) f12_singles: Option<f64>,
    /// The part of `f12_doubles` that couples the F12 pair functions to the
    /// conventional doubles.
    #[pyo3(get)]
    pub(crate) f12_coupling: Option<f64>,
    /// The Slater exponent the F12 correction used, Bohr^-1 (`None` without F12).
    #[pyo3(get)]
    pub(crate) f12_gamma: Option<f64>,
}

stored_method_result!(PyRiMp2Result, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyRiMp2Result {
    /// Validation certificate of this result (see `RhfResult.certificate`):
    /// capability `"rimp2"` (`"att-rimp2"` for `run_terfc_rimp2`), the grade
    /// capped by the reference SCF's, the auxiliary basis, frozen core and
    /// correlation operator, the reference's approximations as `scf <name>`,
    /// and for a local run the local-scheme cap and warnings.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Analytic nuclear gradient of `total_energy` as an (natoms, 3) array in
    /// Hartree/Bohr, rows in the Molecule's atom order; `None` unless the
    /// result came from `run_rimp2(..., with_gradient=True)`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.gradient_data
            .as_ref()
            .map(|g| PyArray2::from_array(py, g))
    }
    /// Precision provenance of the MP2 correlation energy (the
    /// `rimp2-energy` kernel): `{"precision": "f64", "counter_scope": "process", "kernels": []}` for an
    /// all-f64 run. See `RhfResult.precision` for the schema.
    #[getter]
    fn precision(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        precision_dict(py, &self.precision_rec)
    }
    /// Precision provenance of the reference SCF (see `RhfResult.precision`).
    #[getter]
    fn scf_precision(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        precision_dict(py, &self.scf_precision_rec)
    }
    /// The local model: `None` for the exact RI-MP2, else a dict with
    /// `scheme`, `eps`, `keep_fraction`, `pair_fraction`, `integral_direct`,
    /// `e_corr_canonical_ri` (`None` unless `compute_reference=True`), the
    /// solver counters and the model certificate (maps, precision, CG
    /// state, `validation_grade`, `eps_trust`, `warnings`, `build_commit`,
    /// `build_dirty`).
    #[getter]
    fn local(&self, py: Python<'_>) -> Option<Py<pyo3::types::PyDict>> {
        self.local.as_ref().map(|d| d.clone_ref(py))
    }
    fn __repr__(&self) -> String {
        format!(
            "RiMp2Result(total_energy={:.10}, mp2_corr={:.10})",
            self.total_energy, self.mp2_corr
        )
    }
    fn __str__(&self) -> String {
        format!(
            "RI-MP2 {} Total Energy: {:.10} Ha ({}: {:.10}, corr: {:.10}{}, SCF J/K: {})",
            if self.local.is_some() {
                "(local)"
            } else {
                "(exact)"
            },
            self.total_energy,
            self.reference,
            self.rhf_energy,
            self.mp2_corr,
            self.e_singles
                .map_or(String::new(), |e| format!(", singles: {e:.10}")),
            self.jk_label,
        )
    }
}

/// `cg_energy_target=` of `run_rimp2`: a float (Hartree) or the string
/// `"strict"`, as the CLI's `[local] cg_energy_target`, validated there. A
/// bool is refused rather than read as 1.0 / 0.0 Ha.
fn parse_cg_energy_target(
    v: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<ferric_cli::CgEnergyTargetSpec>> {
    use ferric_cli::CgEnergyTargetSpec::{Ha, Keyword};
    number_or_word(v, (Ha, Keyword)).map_err(|()| {
        crate::errors::input_err(
            "cg_energy_target must be an energy in Hartree (float > 0) or \"strict\"",
        )
    })
}

/// `gate_cal=` of `run_rimp2`: a number or `"off"`, as the CLI's `[local] gate_cal`,
/// validated there.
fn parse_gate_cal(v: Option<&Bound<'_, PyAny>>) -> PyResult<Option<ferric_cli::GateCalSpec>> {
    use ferric_cli::GateCalSpec::{Cal, Keyword};
    number_or_word(v, (Cal, Keyword))
        .map_err(|()| crate::errors::input_err("gate_cal must be a number (float > 0) or \"off\""))
}

/// A keyword argument that is a number or a word, as a key of the CLI; a bool is neither.
fn number_or_word<T>(
    v: Option<&Bound<'_, PyAny>>,
    (number, word): (fn(f64) -> T, fn(String) -> T),
) -> Result<Option<T>, ()> {
    let Some(v) = v else { return Ok(None) };
    if v.is_instance_of::<pyo3::types::PyBool>() {
        return Err(());
    }
    if let Ok(w) = v.extract::<String>() {
        return Ok(Some(word(w)));
    }
    v.extract::<f64>().map(|x| Some(number(x))).map_err(|_| ())
}

/// Resolve the `local=` / `eps=` / `compute_reference=` / `integral_direct=`
/// (+ integral-direct knobs) kwargs of `run_rimp2` / `run_drpa` /
/// `run_linlccd` with the SAME rules as the CLI's `[local]` section
/// (`ferric_cli::LocalCfg::model`): `local` is `None`/`"none"` (exact) or
/// `"amplitude-threshold"`; `eps` is required with the threshold and refused
/// without it; `compute_reference` and every integral-direct knob are refused
/// on the exact method. `Ok(None)` is the exact method. Errors are
/// `ValueError`, raised before any SCF.
pub(crate) fn local_model_from_kwargs(
    fname: &str,
    cfg: ferric_cli::LocalCfg,
) -> PyResult<Option<ferric_cli::LocalModel>> {
    cfg.model().map_err(|e| {
        crate::errors::input_err(format!(
            "{fname}: {} (Python kwargs mirror the CLI [local] keys: local= is scheme, \
             compute_reference= is reference)",
            e.trim_start_matches("[local] ")
        ))
    })
}

/// The integral-direct maps and pair gate of a local model, as local MP2
/// resolves them; `None` on the in-core route.
pub(crate) type DirectRoute = Option<(ferric_mp2::lmp2_direct::DirectConfig, Option<f64>)>;

/// [`local_model_from_kwargs`] with `gate_cal=` and the [`DirectRoute`] that
/// `integral_direct = True` selects.
pub(crate) fn local_model_and_route(
    method: &str,
    mut cfg: ferric_cli::LocalCfg,
    gate_cal: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<ferric_cli::LocalModel>, DirectRoute)> {
    cfg.gate_cal = parse_gate_cal(gate_cal)?;
    let model = local_model_from_kwargs(method, cfg)?;
    let direct = model.as_ref().and_then(|m| {
        let gate = m.direct.as_ref()?.gate_cal;
        Some((m.rimp2_configs(0, None).1?, gate))
    });
    Ok((model, direct))
}

/// Local dRPA on the route of `direct`.
fn drpa_local_solve(
    dfbs: &ferric_scf::PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &ferric_mp2::drpa_amplitude::AmplitudeDrpaConfig,
    direct: &DirectRoute,
) -> PyResult<ferric_mp2::drpa_amplitude::AmplitudeDrpaResult> {
    use ferric_mp2::drpa_amplitude::{amplitude_drpa_direct_on, amplitude_drpa_on};
    match direct {
        Some((dcfg, gate)) => {
            let mut cfg = cfg.clone();
            cfg.pair_gate_cal = *gate;
            amplitude_drpa_direct_on(dfbs, rhf, &cfg, dcfg)
        }
        None => amplitude_drpa_on(dfbs, rhf, cfg),
    }
    .map_err(make_err)
}

/// The shared early check of the local route of `run_drpa` (eps = 0 is the
/// exact solve through it), BEFORE the SCF: what the route of `direct` holds.
fn drpa_preflight(
    (mol, nbas, naux): (&ferric_core::mol::Molecule, usize, usize),
    cfg: &ferric_mp2::drpa_amplitude::AmplitudeDrpaConfig,
    direct: &DirectRoute,
) -> PyResult<()> {
    use ferric_mp2::drpa_amplitude::LocalDrpaMemory;
    use ferric_mp2::local_memory::{local_memory_check, LocalShapes};
    let shapes = LocalShapes::pre_scf(mol, nbas, naux, cfg.frozen_core).map_err(make_err)?;
    let model = LocalDrpaMemory {
        eps: cfg.eps,
        diis: cfg.diis,
        direct: direct
            .as_ref()
            .map(|(d, gate)| d.virt_radius_bohr.is_none() && gate.is_none()),
    };
    local_memory_check("run_drpa", &model, &shapes, cfg.eri3_budget_bytes).map_err(|e| {
        pyo3::exceptions::PyMemoryError::new_err(format!(
            "{e}\nrun_rpa computes the same exact dRPA energy (to its \
             frequency-quadrature error) at far lower memory; local=\"amplitude-threshold\" \
             with eps= is the local approximation."
        ))
    })?;
    Ok(())
}

/// Local LinLCCD on the route of `direct`.
fn linlccd_local_solve(
    dfbs: &ferric_scf::PreparedAux<'_>,
    rhf: &ScfResult,
    mut cfg: ferric_cc::linlccd_amplitude::AmplitudeLinLccdConfig,
    direct: &DirectRoute,
    variant: ferric_cc::linlccd::LadderVariant,
) -> PyResult<ferric_cc::linlccd_amplitude::AmplitudeLinLccdResult> {
    use ferric_cc::linlccd_amplitude::{amplitude_linlccd_direct_on, amplitude_linlccd_on};
    match direct {
        Some((dcfg, gate)) => {
            cfg.pair_gate_cal = *gate;
            amplitude_linlccd_direct_on(dfbs, rhf, &cfg, dcfg, variant)
        }
        None => amplitude_linlccd_on(dfbs, rhf, &cfg, variant),
    }
    .map_err(make_err)
}

/// The `local` dict of a local LinLCCD result, with whether it took the direct
/// route and the exact energy of the reference.
fn linlccd_dict<'py>(
    py: Python<'py>,
    model: (f64, ferric_mp2::certificate::LocalMaps),
    r: &ferric_cc::linlccd_amplitude::AmplitudeLinLccdResult,
    (direct, e_corr_exact): (bool, Option<f64>),
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = local_dict(py, model, r.keep_fraction, direct)?;
    d.set_item("cg_iterations", r.cg_iterations)?;
    d.set_item("converged", r.cg_converged)?;
    d.set_item("pp_factors", r.pp_factors)?;
    d.set_item("e_corr_exact", e_corr_exact)?;
    Ok(d)
}

/// The `local` dict every local result carries: scheme, threshold, the maps
/// beside it (`LocalMaps::fields`), kept fraction, whether the integral-direct path ran.
pub(crate) fn local_dict<'py>(
    py: Python<'py>,
    (eps, maps): (f64, ferric_mp2::certificate::LocalMaps),
    keep_fraction: f64,
    integral_direct: bool,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    d.set_item(
        "scheme",
        ferric_cli::LocalScheme::AmplitudeThreshold.as_str(),
    )?;
    d.set_item("eps", eps)?;
    for (k, v) in maps.fields() {
        d.set_item(k, v)?;
    }
    d.set_item("keep_fraction", keep_fraction)?;
    d.set_item("integral_direct", integral_direct)?;
    Ok(d)
}

/// The solver/pattern counters and stage timings of an LMP2 result, into
/// its `local` dict.
pub(crate) fn set_lmp2_counters(
    d: &Bound<'_, pyo3::types::PyDict>,
    r: &ferric_mp2::lmp2_amplitude::AmplitudeLmp2Result,
    reference: bool,
) -> PyResult<()> {
    d.set_item("pair_fraction", r.pair_fraction)?;
    d.set_item(
        "e_corr_canonical_ri",
        reference.then_some(r.e_corr_canonical_ri),
    )?;
    d.set_item("dom_mean", r.dom_mean)?;
    d.set_item("dom_max", r.dom_max)?;
    d.set_item("cg_iterations", r.cg_iterations)?;
    d.set_item("cg_lanczos_kappa_lower", r.cg_lanczos_kappa_est)?;
    d.set_item("block_density_mean", r.block_density_mean)?;
    d.set_item("block_density_min", r.block_density_min)?;
    d.set_item("n_pairs_unique", r.n_pairs_unique)?;
    d.set_item("gate_on", r.gate_on)?;
    d.set_item("t_spaces_s", r.timings.t_spaces_s)?;
    d.set_item("t_assembly_s", r.timings.t_assembly_s)?;
    d.set_item("t_solve_s", r.timings.t_solve_s)
}

/// The integral-direct assembly counters and stage timers, into an LMP2
/// result's `local` dict.
pub(crate) fn set_direct_stats(
    d: &Bound<'_, pyo3::types::PyDict>,
    st: &ferric_mp2::lmp2_direct::DirectStats,
) -> PyResult<()> {
    let seconds_and_means = [
        ("strip_rows_mean", st.strip_rows_mean),
        ("strip_cols_mean", st.strip_cols_mean),
        ("virt_cand_mean", st.virt_cand_mean),
        ("t_maps_s", st.t_maps_s),
        ("t_eri3_s", st.t_eri3_s),
        ("t_eri3_fill_thread_s", st.t_eri3_fill_thread_s),
        ("t_eri3_eval_thread_s", st.t_eri3_eval_thread_s),
        ("t_eri3_scatter_thread_s", st.t_eri3_scatter_thread_s),
        ("t_eri3_transform_thread_s", st.t_eri3_transform_thread_s),
        ("batch_work_max_s", st.batch_work_max_s),
        ("batch_work_mean_s", st.batch_work_mean_s),
        ("t_metric_s", st.t_metric_s),
        ("t_pairs_s", st.t_pairs_s),
        ("t_pair_skip_s", st.t_pair_skip_s),
        ("t_loc_s", st.t_loc_s),
    ];
    for (key, x) in seconds_and_means {
        d.set_item(key, x)?;
    }
    let counts = [
        ("strip_rows_max", st.strip_rows_max),
        ("strip_cols_max", st.strip_cols_max),
        ("virt_cand_max", st.virt_cand_max),
        ("n_batches", st.n_batches),
        ("n_pairs_here", st.n_pairs_here),
        ("n_fit_solves", st.n_fit_solves),
        ("fit_bytes", st.fit_bytes),
        ("n_pair_waves", st.n_pair_waves),
        ("pair_products_at_once", st.pair_products_at_once),
        ("n_strip_passes", st.n_strip_passes),
        ("n_pairs_proved_empty", st.n_pairs_proved_empty),
        ("n_pairs_empty", st.n_pairs_empty),
    ];
    for (key, n) in counts {
        d.set_item(key, n)?;
    }
    d.set_item("n_eri3_shell_triples", st.n_eri3_shell_triples)?;
    d.set_item("n_eri3_skipped", st.n_eri3_skipped)?;
    d.set_item("pair_fit_s", st.pair_fit_s.to_vec())?;
    d.set_item("fits_kept", st.fits_kept)?;
    d.set_item("strips_on_disk", st.strips_on_disk)?;
    d.set_item("pair_skip", st.pair_skip.as_config_str())?;
    Ok(())
}

/// Set one certificate entry on `d` (`None`, bool, int, float, str, list of
/// str, or a nested dict).
pub(crate) fn set_cert_item(
    py: Python<'_>,
    d: &Bound<'_, pyo3::types::PyDict>,
    k: &str,
    v: &ferric_mp2::lmp2_certificate::CertValue,
) -> PyResult<()> {
    use ferric_mp2::lmp2_certificate::CertValue as V;
    match v {
        V::Null => d.set_item(k, py.None()),
        V::Bool(b) => d.set_item(k, *b),
        V::Usize(n) => d.set_item(k, *n),
        V::F64(x) => d.set_item(k, *x),
        V::Str(s) => d.set_item(k, s),
        V::StrList(l) => d.set_item(k, l),
        V::Map(m) => {
            let sub = pyo3::types::PyDict::new(py);
            for (sk, x) in m {
                set_cert_item(py, &sub, sk, x)?;
            }
            d.set_item(k, sub)
        }
    }
}

/// Put every LMP2 certificate field
/// ([`ferric_mp2::lmp2_certificate::Lmp2Certificate::fields`]) and the
/// build stamp (`build_commit`, `build_dirty`) into a result's `local`
/// dict — the same entries the CLI writes to its run-log JSON.
pub(crate) fn set_certificate(
    py: Python<'_>,
    d: &Bound<'_, pyo3::types::PyDict>,
    cert: &ferric_mp2::lmp2_certificate::Lmp2Certificate,
) -> PyResult<()> {
    for (k, v) in cert.fields() {
        set_cert_item(py, d, k, &v)?;
    }
    d.set_item("build_commit", ferric_build_info::COMMIT)?;
    d.set_item("build_dirty", ferric_build_info::DIRTY)?;
    Ok(())
}

/// `run_rimp2`'s compute: `(reference SCF energy, MP2 correlation, total)`.
///
/// multiplicity > 1: UHF + unrestricted RI-MP2 (`solve_rhf` refuses the
/// molecule; see `ferric_scf::rhf::require_closed_shell`), or ROHF with
/// `reference = (.., true)`. A non-converged SCF is an error on every route.
pub(crate) fn rimp2_energies(
    mol: Molecule,
    basis_set: &basis::BasisSet,
    auxbasis: &basis::BasisSet,
    (rhf_config, df_guess): (&RhfConfig, &ferric_scf::ladder::DfGuessPlan),
    mp2_config: &RiMp2Config,
    extras: Rimp2Extras<'_>,
) -> Result<Rimp2Energies, DriverError> {
    let Rimp2Extras {
        with_gradient,
        reference_file,
        rohf,
        f12,
    } = extras;
    // `FERRIC_TIMING` table of the whole call: with a read reference, the
    // `reference` row is the file read and its Tr[D h] check, not an SCF.
    let mut acc = ferric_core::timing::PhaseAccumulator::new().report_on_drop("run_rimp2 driver");
    let tok = acc.begin("prepare system (basis + Schwarz)");
    let sys = PreparedSystem::new(mol, basis_set)?;
    acc.stop(tok);
    let tok = acc.begin("prepare aux basis");
    let dfbs = sys.prepare_aux(auxbasis)?;
    acc.stop(tok);
    let (mol, op) = (sys.mol(), sys.op());
    let f12 = f12.map(|req| (req, req.config(mp2_config)));
    if let Some((req, cfg)) = &f12 {
        ferric_mp2::f12_memory::mp2_f12_preflight(mol, basis_set, &req.cabs, cfg)?;
    }
    let tok = acc.begin("reference (solve or read)");
    let (scf, read_from) = if rohf {
        solve_open_shell_reference(
            reference_file,
            &sys,
            rhf_config,
            ferric_scf::Spin::RestrictedOpen,
        )?
    } else {
        solve_reference(reference_file, &sys, rhf_config, df_guess)?
    };
    acc.stop(tok);
    let tok = acc.begin("RI-MP2 energy (ri_mp2_on)");
    let (mp2_corr, e_singles, total_energy, precision) = if scf.spin == ferric_scf::Spin::Restricted
    {
        let mp2 = ferric_mp2::rimp2::ri_mp2_on(&dfbs, &scf, mp2_config)?;
        (mp2.mp2_corr, None, mp2.total_energy, mp2.precision)
    } else {
        let u = ferric_mp2::u_rimp2::u_ri_mp2_on(&dfbs, &scf, mp2_config)?;
        let e_s = u.e_singles.map(|s| s.total());
        (u.mp2_corr, e_s, u.total_energy, u.precision)
    };
    acc.stop(tok);
    let tok = acc.begin("MP2-F12 correction");
    let f12_result = match &f12 {
        Some((req, cfg)) => {
            let nocc = (mol.nelec() / 2) as usize;
            Some(ferric_mp2::f12_mp2::mp2_f12_correction(
                mol,
                basis_set,
                &req.cabs,
                scf.mos_r(),
                scf.eps_r(),
                nocc,
                cfg,
            )?)
        }
        None => None,
    };
    acc.stop(tok);
    let (mp2_corr, total_energy) = match &f12_result {
        Some(f) => (mp2_corr, total_energy + f.total()),
        None => (mp2_corr, total_energy),
    };
    let tok = acc.begin("gradient + certificate");
    // Closed shell only: `run_rimp2` refuses an open-shell gradient first.
    let gradient = with_gradient
        .then(|| {
            ferric_mp2::gradient::rimp2_gradient_analytical_on(
                &dfbs,
                &scf,
                mp2_config,
                rhf_config.external_potential.as_ref(),
            )
        })
        .transpose()?;
    let reference = with_read_route(
        reference_certificate(mol, &scf, rhf_config, basis_set),
        read_from,
    );
    let certificate = ferric_mp2::certificate::with_rimp2_envelope(
        ferric_mp2::certificate::rimp2_certificate(
            &reference,
            &auxbasis.name,
            mp2_config,
            &op,
            &precision,
        ),
        &reference,
        mol,
        basis_set,
        auxbasis,
    );
    let certificate = match (&f12_result, &f12) {
        (Some(r), Some((req, _))) => certificate
            .with_approximation(
                "f12",
                format!(
                    "MP2-F12 3C, SP fixed amplitudes, {} geminal, gamma {}, CABS {}, \
                     geminal integrals {}",
                    req.geminal.as_str(),
                    r.gamma,
                    req.cabs.name,
                    req.fit
                        .as_ref()
                        .map_or("exact".to_string(), |b| format!("robust DF {}", b.name))
                ),
            )
            .cap_grade(
                ferric_mp2::f12_mp2::certificate_grade(req.geminal, req.fit.is_some()).0,
                ferric_mp2::f12_mp2::certificate_grade(req.geminal, req.fit.is_some()).1,
            ),
        _ => certificate,
    };
    acc.stop(tok);
    Ok(Rimp2Energies {
        f12: f12_result,
        certificate,
        gradient,
        scf_energy: scf.energy,
        mp2_corr,
        e_singles,
        reference: reference_name(&scf),
        total_energy,
        precision,
        scf_precision: scf.precision,
    })
}

/// The optional parts of a [`rimp2_energies`] call.
pub(crate) struct Rimp2Extras<'a> {
    pub(crate) with_gradient: bool,
    pub(crate) reference_file: Option<&'a ReferenceFile>,
    /// Solve (or read) an ROHF reference in place of RHF/UHF.
    pub(crate) rohf: bool,
    pub(crate) f12: Option<&'a F12Request>,
}

/// A validated `run_rimp2(f12_cabs=...)` request.
#[derive(Clone)]
pub(crate) struct F12Request {
    pub(crate) cabs: basis::BasisSet,
    pub(crate) gamma: f64,
    pub(crate) fit: Option<basis::BasisSet>,
    pub(crate) geminal: ferric_mp2::f12_mp2::Geminal,
}

impl F12Request {
    /// The library settings, with the frozen core and memory budget of the RI-MP2 run.
    fn config(&self, mp2: &RiMp2Config) -> ferric_mp2::f12_mp2::F12Config {
        ferric_mp2::f12_mp2::F12Config {
            gamma: self.gamma,
            frozen_core: mp2.frozen_core,
            fit_aux: self.fit.clone(),
            geminal: self.geminal,
            memory_budget_bytes: mp2.memory_budget_bytes,
            ..Default::default()
        }
    }
}

/// The raw `f12_*` keywords of `run_rimp2`.
pub(crate) struct F12Kwargs<'a> {
    pub(crate) cabs: Option<&'a PyBasisSet>,
    pub(crate) gamma: Option<f64>,
    pub(crate) df_aux: Option<&'a PyBasisSet>,
    /// `f12_geminal`: `"slater"` (default) or `"stg-6g"`.
    pub(crate) geminal: Option<&'a str>,
    /// `k_builder`: `"cosx"` is a seminumerical exchange, not the exact reference.
    pub(crate) k_builder: Option<&'a str>,
    /// `relativistic=`: refused with F12 (the F12 Fock matrix is nonrelativistic).
    pub(crate) relativistic: Option<&'a str>,
}

/// Validate the `f12_*` keywords: the same rules as the CLI `[f12]` section.
pub(crate) fn f12_request(
    kw: &F12Kwargs<'_>,
    basis_set: &PyBasisSet,
    (mol, kappa, with_gradient, jk): (&Molecule, Option<f64>, bool, &ferric_scf::scf_jk::ScfJk),
) -> PyResult<Option<F12Request>> {
    let Some(cabs) = kw.cabs else {
        if kw.gamma.is_some() || kw.df_aux.is_some() || kw.geminal.is_some() {
            return Err(crate::errors::input_err(
                "run_rimp2: f12_gamma / f12_df_aux / f12_geminal belong to the MP2-F12 correction; pass \
                 f12_cabs to turn it on",
            ));
        }
        return Ok(None);
    };
    let refuse = |why: &str| {
        Err(crate::errors::input_err(format!(
            "run_rimp2: f12_cabs {why}"
        )))
    };
    if mol.multiplicity > 1 {
        return refuse(
            "is closed-shell only: the F12 intermediates are spin-adapted for an RHF reference",
        );
    }
    if with_gradient || kappa.is_some() {
        return refuse("is an energy: it cannot be combined with with_gradient=True or kappa");
    }
    if jk.mode != ferric_scf::scf_jk::ScfJkMode::Exact {
        return refuse("needs the four-centre reference (scf_jk=\"exact\", the default)");
    }
    if kw.k_builder.is_some_and(|k| k.eq_ignore_ascii_case("cosx")) {
        return refuse(
            "needs the four-centre reference: k_builder=\"cosx\" is a seminumerical exchange",
        );
    }
    if kw.relativistic.is_some() {
        return refuse(
            "is nonrelativistic: the F12 Fock matrix is built from the nonrelativistic core \
             Hamiltonian, so an X2C reference (relativistic=\"x2c1e\") would mix two Hamiltonians",
        );
    }
    if !basis_set.inner.ecps.is_empty() {
        return refuse("does not support effective core potentials");
    }
    let gamma = match kw.gamma {
        Some(g) => g,
        None => ferric_mp2::f12_mp2::default_gamma(&basis_set.inner.name).ok_or_else(|| {
            crate::errors::input_err(format!(
                "run_rimp2: f12_gamma is required for basis \"{}\": the published exponents \
                 exist for cc-pvdz-f12 (0.9), cc-pvtz-f12 (1.0) and cc-pvqz-f12 (1.1) only",
                basis_set.inner.name
            ))
        })?,
    };
    if !(gamma.is_finite() && gamma > 0.0) {
        return Err(crate::errors::input_err(format!(
            "run_rimp2: f12_gamma must be finite and > 0 (got {gamma})"
        )));
    }
    let geminal = kw
        .geminal
        .map(ferric_mp2::f12_mp2::Geminal::parse)
        .transpose()
        .map_err(|e| crate::errors::input_err(format!("run_rimp2: f12_geminal: {e}")))?
        .unwrap_or_default();
    if geminal == ferric_mp2::f12_mp2::Geminal::Stg6g && kw.df_aux.is_some() {
        return refuse(
            "with f12_geminal=\"stg-6g\" has exact four-index integrals only: drop f12_df_aux",
        );
    }
    Ok(Some(F12Request {
        cabs: cabs.inner.clone(),
        gamma,
        fit: kw.df_aux.map(|b| b.inner.clone()),
        geminal,
    }))
}

/// What [`rimp2_energies`] returns: the energies and both precision records.
pub(crate) struct Rimp2Energies {
    /// The MP2-F12 correction when requested (already added to `total_energy`).
    pub(crate) f12: Option<ferric_mp2::f12_mp2::F12Result>,
    pub(crate) scf_energy: f64,
    pub(crate) mp2_corr: f64,
    pub(crate) e_singles: Option<f64>,
    /// "RHF", "UHF" or "ROHF".
    pub(crate) reference: String,
    pub(crate) total_energy: f64,
    pub(crate) precision: ferric_core::gpu::provenance::PrecisionRecord,
    pub(crate) scf_precision: ferric_core::gpu::provenance::PrecisionRecord,
    pub(crate) certificate: ferric_core::certificate::Certificate,
    /// `dE_total/dR` (natoms x 3, Hartree/Bohr) when requested.
    pub(crate) gradient: Option<Array2<f64>>,
}

/// The attenuated-correlation kwargs of `run_rimp2` as the CLI's `[mp2]`
/// keys, plus whether any was set.
pub(crate) fn att_keys_from_kwargs(
    att_operator: Option<String>,
    omega: Option<f64>,
    att_r0: Option<f64>,
    att_omega: Option<f64>,
) -> (ferric_cli::Mp2Cfg, bool) {
    let keys = ferric_cli::Mp2Cfg {
        att_operator,
        omega,
        att_r0,
        att_omega,
        ..Default::default()
    };
    let sets = keys.att_operator.is_some()
        || keys.omega.is_some()
        || keys.att_r0.is_some()
        || keys.att_omega.is_some();
    (keys, sets)
}

pub(crate) fn att_keys_on_exact_error() -> PyErr {
    crate::errors::input_err(
        "run_rimp2: att_operator / omega / att_r0 / att_omega select the attenuated \
         correlation operator of the LOCAL (amplitude-threshold) MP2 and are not read \
         by the exact method; use run_terfc_rimp2 / run_attenuated_rimp2 for exact \
         attenuated RI-MP2, or set local=\"amplitude-threshold\"",
    )
}

/// Correlation operator of a local `run_rimp2`: Coulomb unless an attenuator
/// was selected (the SCF is always full Coulomb). Strict, shared with the
/// CLI's `Mp2Cfg::att_rimp2_operator`.
pub(crate) fn local_correlation_operator(
    att_keys: Option<&ferric_cli::Mp2Cfg>,
    model: &ferric_cli::LocalModel,
    basis_name: &str,
) -> PyResult<Operator> {
    let value_err = crate::errors::input_err;
    let Some(k) = att_keys else {
        return Ok(Operator::coulomb());
    };
    if k.att_operator.is_none() {
        return Err(value_err(
            "run_rimp2: omega / att_r0 / att_omega parameterize an attenuated operator and \
             would be silently ignored without att_operator; set att_operator=\"erfc\" \
             (omega) or \"terfc\" (att_r0, att_omega), or remove them"
                .to_string(),
        ));
    }
    let op = k
        .att_rimp2_operator(basis_name)
        .map_err(|e| value_err(format!("run_rimp2: {e}")))?;
    if matches!(op.kind, ferric_integrals::operator::OperatorKind::Terfc)
        && model.direct.as_ref().is_some_and(|d| d.schwarz_skip > 0.0)
    {
        ferric_integrals::schwarz::check_terfc_parameters_validated(op)
            .map_err(|e| value_err(format!("run_rimp2: integral_direct: {e}")))?;
    }
    Ok(op)
}

/// Resolution-of-identity (density-fitted) MP2. Runs its own internal SCF
/// first (via `k_builder`, same convention as `run_rhf`'s `k_builder`
/// kwarg), then the RI-MP2 correlation energy using `auxbasis` as the
/// fitting basis.
///
/// EXACT by default. `local="amplitude-threshold"` with `eps=` (required: the
/// threshold is part of the model and has no default) runs the
/// amplitude-threshold local MP2, whose cutoff is smooth over the width
/// `switch_ratio` (default 2; 1 is the sharp mask), instead (WSHG23 single threshold,
/// closed-shell, `task` energy only); `eps=0` reproduces the exact RI-MP2.
/// `compute_reference=True` also computes the exact RI-MP2 and puts it in
/// `result.local["e_corr_canonical_ri"]`. `integral_direct=True` selects the
/// integral-direct local MP2, which never forms the global 3-index tensor;
/// its locality maps are `aux_radius` (Bohr, default 10.0; the fitting functions of each
/// occupied fade out from there to 1.3 times it), `virt_radius`
/// (Bohr, 20.0), `ao_tail` (1e-4), `schwarz_skip` (1e-5; 0 disables the cut), `eri3_pass` (`"aux-major"`, or `"batches"`), `batch_merge` (1 under aux-major, which rejects larger values; 4 under batches), `gate_cal` (pair gate, 40; larger keeps more pairs, `"off"` keeps all) and
/// `virt_schwarz_kappa` (off), plus `pair_skip` (`"auto"`: the provable-empty
/// pair skip, on for an attenuated operator; `"on"`, `"off"`, `"audit"`) and `exact_gate`
/// (false; true makes every integral the occupied gate reads), the same names and defaults as the CLI's
/// `[local]` keys. On both the in-core and the integral-direct path,
/// `fock_screen` (default true) runs the Fock-propagated mask screen, κ = 1;
/// false keeps the plain integral mask. In core only, `mask_certificate=True`
/// adds the Hylleraas mask certificate, `result.local["mask_certificate"]`
/// (`ferric_mp2::lmp2_mask_certificate`: bounds on the mask error for the
/// RI integrals solved, an estimate, the interval; f64 rounding not included).
/// The rules are the CLI's: every local kwarg is a
/// `ValueError` on the exact method, and `kappa` is a `ValueError` on the
/// local one (it reads only `frozen_core` and `auxbasis`).
///
/// Local runs only: `orbitals=(C, e)` with `reference_energy=E` runs the
/// local model on caller-supplied orbitals instead of solving an SCF: C is
/// (nbf, k) and AO-orthonormal (max |C^T S C - I| <= 1e-8), lowest nelec/2
/// occupied, e ascending; they are the canonical orbitals of the Fock matrix
/// S C diag(e) C^T S. `rhf_energy` is E, `reference` is "supplied", and the
/// certificate's reference is an ungraded "supplied-orbitals" entry. Both are
/// needed together, only with `local=`, and every keyword that configures the
/// skipped SCF is a ValueError beside them.
///
/// Local runs only: `att_operator="erfc"|"terfc"` runs the local MP2 of the
/// ATTENUATED correlation (SCF stays full Coulomb) with the CLI's
/// `[mp2]` keys of the same names: `omega` (A^-1, erfc, default 0.420),
/// `att_r0` (A, terfc, default: the basis-aware table, ValueError for an untabulated basis) and `att_omega` (A^-1, terfc only: the
/// decoupled seam sharpness, `Operator::terfc_with_omega`; omitted = the
/// linked 1/(r0*sqrt2)). Omitted `att_operator` is the Coulomb operator.
/// terfc needs the terf tables (`pip install "ferric[terf]"`); with `integral_direct=True` it takes
/// the same `schwarz_skip` cut as the other operators (Schwarz factors from
/// the terfc engine's own diagonals; `schwarz_skip=0.0` evaluates every
/// triple). These four are a
/// `ValueError` on the exact method (use `run_terfc_rimp2` /
/// `run_attenuated_rimp2` there).
///
/// Local runs only: `cg_energy_target` (the CLI's `[local] cg_energy_target`)
/// is the stopping rule of the amplitude PCG. Omitted (default): a 1e-7 Ha
/// energy target, stopping at the residual that puts the solver-error bound
/// at a quarter of the target, never above relres 1e-4. A float (Hartree,
/// finite and > 0) sets another target; `"strict"` is the earlier rule,
/// relres 1e-6 tightened while the bound exceeds 1e-10 Ha (bit-identical).
/// A `ValueError` on the exact method.
///
/// The reference follows the molecule's multiplicity: RHF + closed-shell
/// RI-MP2 for a singlet, UHF + unrestricted RI-MP2 (UMP2, as PySCF's
/// `mp.MP2(uhf)`) for multiplicity > 1. `result.reference` says which.
/// `reference="rohf"` (open shell, exact energy only; "uhf" is the default)
/// takes a ROHF reference: the doubles run on each spin's semicanonical
/// orbitals and the singles energy sum |f_ia|^2/(e_i - e_a), which does not
/// vanish there, is `result.e_singles` and part of `total_energy`.
/// `kappa` (kappa-regularized MP2) exists for the closed-shell kernel only
/// and raises ValueError on an open-shell molecule rather than being
/// silently dropped.
///
/// `auxbasis` is the RI auxiliary basis (e.g. a bundled `*-ri`/`*-rifit` set
/// such as `"cc-pvdz-ri"` for orbital basis `"cc-pvdz"`, or `"def2-svp-rifit"`
/// for `"def2-svp"`) — NOT the SCF's own `df_j_aux`/`df_k_aux`. Omitted, or
/// `None`, it is the set matched to the orbital basis
/// (`matched_ri_auxbasis`), or `cc-pvdz-ri` with a warning on stderr when none
/// is bundled; every correlated energy driver reads it so, except `run_opmp3`
/// and `run_rpax`, where `None` is exact integrals. See the quickstart
/// (site/src/using/quickstart.md) for a worked pairing.
///
/// `frozen_core` (default 0) excludes that many lowest-energy occupied
/// orbitals from the correlation treatment.
///
/// `scf_jk` sets how the reference SCF builds J/K: "exact" (default,
/// four-centre), "rijk" (RI-J + RI-K) or "rijcosx" (RI-J + COSX K), fitted
/// on `jk_auxbasis` (a bundled JK-fit name, default the set matched to the
/// orbital basis; never `auxbasis`). Strict: an unknown mode, `jk_auxbasis` with "exact",
/// or a `k_builder` the mode overrides raise ValueError. Echoed as
/// `result.scf_jk` / `result.jk_auxbasis`.
///
/// Raises if the internal SCF does not converge.
///
/// Returns a [`RiMp2Result`](PyRiMp2Result) with `total_energy` (reference +
/// MP2 correlation), `rhf_energy` (the reference SCF energy, RHF or UHF),
/// `mp2_corr` (the correlation energy alone, always negative), `reference`
/// ("RHF" or "UHF") and `local` (`None` for the exact method, else the
/// local model dict).
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` (`run_uhf` for an open-shell molecule) solves.
/// `local="amplitude-threshold"` leaves the core an ECP replaces out of the minimal basis that
/// defines its valence virtuals.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
///
/// `save_reference` / `read_reference` / `read_reference_other_build` (exact
/// energy only): write the converged reference SCF to a file, or read one in
/// place of the solve (`crate::reference_file`; shared with `run_ccsd` and
/// `run_ccsd_t`).
///
/// `relativistic="x2c1e"` (default None, nonrelativistic): the reference SCF
/// uses the spin-free X2C-1e core Hamiltonian, as in `run_rhf`, and the
/// correlation energy is evaluated on its orbitals (the CLI's
/// `[scf] relativistic` for this kind). Energies only (`with_gradient=True`
/// raises); an ECP atom raises.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, frozen_core=None, k_builder=None, memory_budget_gb=None, kappa=None, local=None, eps=None, compute_reference=None, integral_direct=None, aux_radius=None, virt_radius=None, ao_tail=None, schwarz_skip=None, batch_merge=None, gate_cal=None, virt_schwarz_kappa=None, fock_screen=None, att_operator=None, omega=None, att_r0=None, att_omega=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, virtual_space=None, virtual_tau=None, virtual_tau_loose=None, virtual_solve_radius=None, virtual_boys_tau=None, with_gradient=false, scf_eri=None, lambda_boys=None, save_reference=None, read_reference=None, read_reference_other_build=false, eri3_pass=None, pair_skip=None, relativistic=None, cg_energy_target=None, scf_df_guess=None, reference_file=None, orbitals=None, reference_energy=None, scf_ri_k_local=None, mask_certificate=None, f12_cabs=None, f12_gamma=None, f12_df_aux=None, f12_geminal=None, reference=None, omega_ang=None, omega_bohr=None, switch_ratio=None, exact_gate=None, localization=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rimp2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    kappa: Option<f64>,
    local: Option<String>,
    eps: Option<f64>,
    compute_reference: Option<bool>,
    integral_direct: Option<bool>,
    aux_radius: Option<f64>,
    virt_radius: Option<f64>,
    ao_tail: Option<f64>,
    schwarz_skip: Option<f64>,
    batch_merge: Option<usize>,
    gate_cal: Option<&Bound<'_, PyAny>>,
    virt_schwarz_kappa: Option<f64>,
    fock_screen: Option<bool>,
    att_operator: Option<String>,
    omega: Option<f64>,
    att_r0: Option<f64>,
    att_omega: Option<f64>,
    scf_jk: Option<&str>,
    jk_auxbasis: Option<&str>,
    scf_ri_j_precision: Option<&str>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    virtual_space: Option<String>,
    virtual_tau: Option<f64>,
    virtual_tau_loose: Option<f64>,
    virtual_solve_radius: Option<f64>,
    virtual_boys_tau: Option<f64>,
    with_gradient: bool,
    scf_eri: Option<&str>,
    lambda_boys: Option<f64>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    read_reference_other_build: bool,
    eri3_pass: Option<String>,
    pair_skip: Option<String>,
    relativistic: Option<&str>,
    cg_energy_target: Option<&Bound<'_, PyAny>>,
    scf_df_guess: Option<bool>,
    reference_file: Option<String>,
    orbitals: Option<(
        numpy::PyReadonlyArray2<'_, f64>,
        numpy::PyReadonlyArray1<'_, f64>,
    )>,
    reference_energy: Option<f64>,
    scf_ri_k_local: Option<f64>,
    mask_certificate: Option<bool>,
    f12_cabs: Option<&PyBasisSet>,
    f12_gamma: Option<f64>,
    f12_df_aux: Option<&PyBasisSet>,
    f12_geminal: Option<&str>,
    reference: Option<&str>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
    switch_ratio: Option<f64>,
    exact_gate: Option<bool>,
    localization: Option<String>,
) -> PyResult<PyRiMp2Result> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_rimp2",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_rimp2",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    let supplied = supplied_orbitals_from_kwargs(
        orbitals,
        reference_energy,
        local.is_some(),
        &[
            ("k_builder", k_builder.is_some()),
            ("scf_jk", scf_jk.is_some()),
            ("jk_auxbasis", jk_auxbasis.is_some()),
            ("scf_ri_j_precision", scf_ri_j_precision.is_some()),
            ("scf_max_iter", scf_max_iter.is_some()),
            ("scf_energy_conv", scf_energy_conv.is_some()),
            ("scf_density_conv", scf_density_conv.is_some()),
            ("scf_ri_k_local", scf_ri_k_local.is_some()),
            ("scf_eri", scf_eri.is_some()),
            ("relativistic", relativistic.is_some()),
            ("scf_df_guess", scf_df_guess.is_some()),
            ("with_gradient", with_gradient),
            (
                "save_reference/read_reference/reference_file",
                save_reference.is_some() || read_reference.is_some() || reference_file.is_some(),
            ),
        ],
    )?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let cg_energy_target = parse_cg_energy_target(cg_energy_target)?;
    let gate_cal = parse_gate_cal(gate_cal)?;
    let reference_file = ReferenceFile::new(
        "run_rimp2",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let (att_keys, sets_att) = att_keys_from_kwargs(att_operator, omega, att_r0, att_omega);
    let (mut rhf_config, jk) = mp2_reference_config(
        "run_rimp2",
        &basis_set.inner.name,
        k_builder,
        memory_budget_gb,
        scf_jk,
        jk_auxbasis,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
        scf_ri_j_precision,
    )?;
    rhf_config.eri = crate::scf::parse_eri(scf_eri)?;
    rhf_config.relativistic = crate::scf::parse_relativistic(relativistic)?;
    if with_gradient && relativistic.is_some() {
        return Err(crate::errors::input_err(
            "run_rimp2: with_gradient=True is not supported with relativistic=\"x2c1e\" \
             (the X2C-1e core Hamiltonian has no analytic nuclear derivative)",
        ));
    }
    let model = local_model_from_kwargs(
        "run_rimp2",
        ferric_cli::LocalCfg {
            scheme: local,
            eps,
            eps_sweep: None,
            reference: compute_reference,
            integral_direct,
            aux_radius,
            virt_radius,
            ao_tail,
            schwarz_skip,
            batch_merge,
            eri3_pass,
            gate_cal,
            virt_schwarz_kappa,
            pair_skip,
            exact_gate,
            fock_screen,
            virtual_space,
            virtual_tau,
            virtual_tau_loose,
            virtual_solve_radius,
            virtual_boys_tau,
            lambda_boys,
            localization,
            cg_energy_target,
            mask_certificate,
            subtraction: None,
            switch_ratio,
        },
    )?;
    if with_gradient {
        refuse_rimp2_gradient(
            &mol.inner,
            model.is_some() || sets_att,
            kappa,
            &rhf_config,
            &jk,
        )?;
    }
    if reference_file.is_some() && (model.is_some() || with_gradient) {
        return Err(crate::errors::input_err(
            "run_rimp2: save_reference / read_reference are supported by the exact energy \
             only, not with local= or with_gradient=True",
        ));
    }
    let rohf = rimp2_reference_is_rohf(
        reference,
        mol.inner.multiplicity,
        model.is_some() || with_gradient,
    )?;
    let df_guess = crate::scf::reference_plan("run_rimp2", scf_df_guess, &rhf_config, &mol.inner)?;
    if model.is_some()
        && (f12_cabs.is_some()
            || f12_gamma.is_some()
            || f12_df_aux.is_some()
            || f12_geminal.is_some())
    {
        return Err(crate::errors::input_err(
            "run_rimp2: f12_cabs / f12_gamma / f12_df_aux / f12_geminal cannot be combined with \
             local=: the F12 correction is formed for the canonical pair energies",
        ));
    }
    if let Some(model) = model {
        return run_rimp2_local(
            py,
            mol,
            basis_set,
            auxbasis,
            frozen_core,
            (&rhf_config, &jk),
            memory_budget_gb,
            kappa,
            &model,
            if sets_att { Some(&att_keys) } else { None },
            &df_guess,
            supplied,
        );
    }
    if sets_att {
        return Err(att_keys_on_exact_error());
    }
    let f12 = f12_request(
        &F12Kwargs {
            cabs: f12_cabs,
            gamma: f12_gamma,
            df_aux: f12_df_aux,
            geminal: f12_geminal,
            k_builder,
            relativistic,
        },
        basis_set,
        (&mol.inner, kappa, with_gradient, &jk),
    )?;
    run_rimp2_exact(
        py,
        mol,
        basis_set,
        auxbasis,
        frozen_core,
        memory_budget_gb,
        kappa,
        (rhf_config, jk),
        with_gradient,
        (reference_file, rohf),
        df_guess,
        f12,
    )
}

/// `run_rimp2(reference=)`, the CLI's `[mp2] reference`: whether the exact
/// open-shell energy runs on ROHF. Set where it would not be read (a singlet,
/// `local=`, `with_gradient=True`) it is a `ValueError`.
fn rimp2_reference_is_rohf(
    reference: Option<&str>,
    multiplicity: usize,
    local_or_gradient: bool,
) -> PyResult<bool> {
    if reference.is_none() {
        return Ok(false);
    }
    let spin = crate::gw::parse_open_shell_reference(reference, "a singlet run_rimp2")?;
    if multiplicity <= 1 {
        return Err(crate::errors::input_err(
            "run_rimp2: reference= applies to an open-shell molecule (multiplicity > 1); a \
             singlet runs on RHF",
        ));
    }
    if local_or_gradient {
        return Err(crate::errors::input_err(
            "run_rimp2: reference= is read by the exact energy only, not with local= or \
             with_gradient=True",
        ));
    }
    Ok(spin == ferric_scf::Spin::RestrictedOpen)
}

/// `run_rimp2(with_gradient=True)` covers what the analytic RI-MP2 gradient
/// (`ferric_mp2::gradient::rimp2_gradient_analytical`) differentiates: the
/// exact closed-shell RI-MP2 on an RHF reference with four-centre J/K
/// (`scf_jk="exact"`, any exact `k_builder`) or RI-J + RI-K on one basis
/// (`scf_jk="rijk"`). Everything else is a `ValueError` before any integral
/// is computed.
pub(crate) fn refuse_rimp2_gradient(
    mol: &Molecule,
    local_or_attenuated: bool,
    kappa: Option<f64>,
    rhf_config: &RhfConfig,
    jk: &ferric_scf::scf_jk::ScfJk,
) -> PyResult<()> {
    let refuse = |what: String| {
        Err(crate::errors::input_err(format!(
            "run_rimp2: with_gradient=True {what}"
        )))
    };
    if mol.multiplicity > 1 {
        return refuse(format!(
            "is closed-shell only, but the molecule has multiplicity {}; the unrestricted \
             RI-MP2 gradient runs through run_optimize(method=\"rimp2\") and \
             run_frequencies(method=\"rimp2\")",
            mol.multiplicity
        ));
    }
    if local_or_attenuated {
        return refuse(
            "differentiates the exact Coulomb RI-MP2 only: remove local= and the \
             att_operator keys"
                .into(),
        );
    }
    if kappa.is_some() {
        return refuse("does not differentiate kappa-regularized MP2: remove kappa".into());
    }
    let rijk = jk.mode == ferric_scf::scf_jk::ScfJkMode::RiJk;
    if (jk.is_fitted() && !rijk)
        || rhf_config.k_builder == Some(ferric_scf::options::KBuilderKind::Cosx)
    {
        return refuse(format!(
            "differentiates a four-centre or an RI-JK reference only (it has no COSX \
             exchange response); got the SCF J/K \"{}\". Use scf_jk=\"exact\" with an exact \
             k_builder, or scf_jk=\"rijk\"",
            jk.label(rhf_config.k_builder)
        ));
    }
    Ok(())
}

/// `run_rimp2`'s exact (canonical RI-MP2) path: RHF + RI-MP2 for a singlet,
/// UHF (or ROHF, `reference.1`) + unrestricted RI-MP2 for multiplicity > 1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rimp2_exact(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: &PyBasisSet,
    frozen_core: Option<usize>,
    memory_budget_gb: Option<f64>,
    kappa: Option<f64>,
    (rhf_config, jk): (RhfConfig, ferric_scf::scf_jk::ScfJk),
    with_gradient: bool,
    (reference_file, rohf): (Option<ReferenceFile>, bool),
    df_guess: ferric_scf::ladder::DfGuessPlan,
    f12: Option<F12Request>,
) -> PyResult<PyRiMp2Result> {
    let raw_mol = mol.inner.clone();
    let ebasis = basis_set.inner.clone();
    let eaux = auxbasis.inner.clone();
    let mp2_budget = budget_bytes_from_gb(memory_budget_gb);
    let open_shell = raw_mol.multiplicity > 1;
    if open_shell && kappa.is_some() {
        return Err(crate::errors::input_err(format!(
            "run_rimp2: kappa is not supported for an open-shell molecule (multiplicity {}): \
             kappa-regularization exists for the closed-shell kernel only. Omit kappa for \
             plain unrestricted RI-MP2.",
            raw_mol.multiplicity
        )));
    }
    let mp2_config = RiMp2Config {
        frozen_core: frozen_core.unwrap_or(0),
        memory_budget_bytes: mp2_budget,
        kappa,
        ..Default::default()
    };
    // A gradient is a geometry task.
    let rhf_config = if with_gradient {
        rhf_config.for_geometry_task()
    } else {
        rhf_config
    };
    // Release the GIL for the SCF + RI-MP2 compute. All captured values are
    // owned clones/locals built above, so nothing Python-borrowed crosses
    // the closure boundary.
    let r = py
        .detach(|| {
            rimp2_energies(
                raw_mol,
                &ebasis,
                &eaux,
                (&rhf_config, &df_guess),
                &mp2_config,
                Rimp2Extras {
                    with_gradient,
                    reference_file: reference_file.as_ref(),
                    rohf,
                    f12: f12.as_ref(),
                },
            )
        })
        .map_err(PyErr::from)?;
    Ok(PyRiMp2Result {
        total_energy: r.total_energy,
        rhf_energy: r.scf_energy,
        mp2_corr: r.mp2_corr,
        e_singles: r.e_singles,
        reference: r.reference,
        local: None,
        scf_jk: jk.mode.as_str().to_string(),
        jk_label: jk.label(rhf_config.k_builder),
        jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
        precision_rec: r.precision,
        scf_precision_rec: r.scf_precision,
        certificate_data: r.certificate,
        gradient_data: r.gradient,
        f12_correction: r.f12.as_ref().map(|f| f.total()),
        f12_doubles: r.f12.as_ref().map(|f| f.doubles()),
        f12_coupling: r.f12.as_ref().map(|f| f.e_coupling),
        f12_singles: r.f12.as_ref().map(|f| f.e_singles),
        f12_gamma: r.f12.as_ref().map(|f| f.gamma),
    })
}

/// The reference-SCF config of every MP2-family energy entry point:
/// `k_builder`, the memory budget, and `scf_jk` / `jk_auxbasis` resolved by
/// the rule the CLI uses (`ferric_scf::scf_jk`): omitted, exact four-centre J
/// and K; `"rijk"` / `"rijcosx"` without `jk_auxbasis`, the JK-fit set matched
/// to the orbital basis `orbital`. Errors are `ValueError` naming `who` (an
/// unknown `k_builder` is [`parse_k_builder`]'s `RuntimeError`), raised before
/// any integral is computed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mp2_reference_config(
    who: &str,
    orbital: &str,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_jk: Option<&str>,
    jk_auxbasis: Option<&str>,
    conv: ScfConv,
    ri_j_precision: Option<&str>,
) -> PyResult<(RhfConfig, ferric_scf::scf_jk::ScfJk)> {
    use ferric_scf::scf_jk::defaults::{omitted_jk, ReferenceClass};
    let omitted = omitted_jk(
        ReferenceClass::HartreeFock,
        ferric_scf::df_j::RiJTask::Energy,
        orbital,
        None,
    );
    let jk = ferric_scf::scf_jk::ScfJk::resolve(
        scf_jk,
        jk_auxbasis,
        k_builder,
        &omitted,
        ferric_scf::scf_jk::ScfJkKeys::PYTHON,
    )
    .map_err(|e| crate::errors::input_err(format!("{who}: {e}")))?;
    if let Some(w) = jk.aux_warning(ferric_scf::scf_jk::ScfJkKeys::PYTHON) {
        eprintln!("[ferric] warning: {who}: {w}");
    }
    let ri_j_precision = parse_ri_j_precision(ri_j_precision)?;
    // `k_builder` is parsed here, last of this helper's keywords but before
    // the calling entry point's method keywords (an unknown spelling was the
    // SCF's refusal, after those, before the bindings parsed it).
    let mut cfg = rhf_config_budgeted(k_builder, budget_bytes_from_gb(memory_budget_gb))?;
    jk.apply(&mut cfg);
    conv.apply(&mut cfg);
    cfg.ri_j_precision = ri_j_precision;
    Ok((cfg, jk))
}

// ── Reference-SCF preamble: see `system.rs` (`prepare`, `prepare_aux`) ──

/// `cfg` turned into the KS reference config of the GW, TDHF, TDDFT and
/// double-hybrid entry points: functional `xc` on the fits `df_aux`
/// ([`crate::DfAuxKwargs::apply`]: omitted, exact four-centre J and K).
pub(crate) fn ks_reference_config(
    mut cfg: RhfConfig,
    xc: &str,
    ri_j_precision: Option<ferric_scf::df_j::RiJPrecision>,
    df_aux: &crate::DfAuxKwargs,
) -> PyResult<RhfConfig> {
    cfg.xc = Some(xc.to_string());
    cfg.ri_j_precision = ri_j_precision;
    df_aux.apply(cfg)
}

/// The converged closed-shell KS reference run through the KS-DFT
/// level-shift ladder (the DIIS-oscillation fallback KS-DFT gets elsewhere),
/// with the config of the rung that ran.
pub(crate) fn ks_ladder_reference(
    sys: &PreparedSystem,
    cfg: RhfConfig,
    plan: &ferric_scf::ladder::DfGuessPlan,
) -> PyResult<(ferric_scf::result::ScfResult, RhfConfig)> {
    let (result, cfg, _) = crate::reference_file::solve_ks_ladder_reference(None, sys, &cfg, plan)?;
    Ok((result.into_converged().map_err(make_err)?, cfg))
}

/// "RHF" or "UHF": what `PreparedSystem::solve_reference` solved.
pub(crate) fn reference_name(scf: &ferric_scf::result::ScfResult) -> String {
    match scf.spin {
        ferric_scf::Spin::Restricted => "RHF",
        ferric_scf::Spin::Unrestricted => "UHF",
        ferric_scf::Spin::RestrictedOpen => "ROHF",
    }
    .to_string()
}

/// The exact-J/K RHF reference of the local dRPA / LinLCCD paths.
pub(crate) fn local_rhf_reference(
    sys: &PreparedSystem,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    conv: ScfConv,
    (who, scf_df_guess): (&str, Option<bool>),
    file: Option<&ReferenceFile>,
) -> PyResult<(ferric_scf::result::ScfResult, Option<String>)> {
    let config = rhf_config_conv(k_builder, budget_bytes_from_gb(memory_budget_gb), conv)?;
    let df_guess = crate::scf::reference_plan(who, scf_df_guess, &config, sys.mol())?;
    Ok(solve_rhf_reference(file, who, sys, &config, &df_guess)?)
}

/// The converged UHF reference of the open-shell branches of `run_mp3`,
/// `run_linlccd` and `run_u_rpax`, with the SCF configuration that solved it
/// (for the certificate) and the read-route provenance of a reference file.
/// The DF-guess rule is `who`'s (an unrestricted reference blocks the
/// pre-stage), the solve is `PreparedSystem::solve_uhf` whatever the
/// multiplicity, and the file keywords store it as the CLI's do.
pub(crate) fn uhf_reference(
    sys: &PreparedSystem,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    conv: ScfConv,
    (who, scf_df_guess): (&str, Option<bool>),
    file: Option<&ReferenceFile>,
) -> PyResult<(
    ferric_scf::result::ScfResult,
    ferric_scf::rhf::RhfConfig,
    Option<String>,
)> {
    let config = rhf_config_conv(k_builder, budget_bytes_from_gb(memory_budget_gb), conv)?;
    crate::scf::reference_plan_for(who, scf_df_guess, &config, sys.mol(), true)?;
    let (scf, read_from) =
        solve_open_shell_reference(file, sys, &config, ferric_scf::Spin::Unrestricted)?;
    Ok((scf, config, read_from))
}

/// Largest |C^T S C - I| `run_rimp2(orbitals=...)` accepts: supplied orbitals
/// must be orthonormal in the AO metric, as an SCF's are.
const SUPPLIED_ORTHONORMALITY_TOL: f64 = 1e-8;

/// Orbitals the caller passed to `run_rimp2(local=..., orbitals=(C, e),
/// reference_energy=E)`, copied and shape-checked; the AO-metric checks need
/// the prepared basis and run in [`SuppliedOrbitals::into_reference`].
pub(crate) struct SuppliedOrbitals {
    c: Array2<f64>,
    e: Vec<f64>,
    energy: f64,
}

/// Parse `orbitals=` / `reference_energy=`: both or neither; only with a
/// `local=` model; and refused beside any keyword that configures the SCF this
/// call would otherwise solve (`conflicts`: name, set?).
fn supplied_orbitals_from_kwargs(
    orbitals: Option<(
        numpy::PyReadonlyArray2<'_, f64>,
        numpy::PyReadonlyArray1<'_, f64>,
    )>,
    reference_energy: Option<f64>,
    local: bool,
    conflicts: &[(&str, bool)],
) -> PyResult<Option<SuppliedOrbitals>> {
    let (c, e) = match (orbitals, reference_energy) {
        (None, None) => return Ok(None),
        (Some(o), Some(_)) => o,
        (Some(_), None) => {
            return Err(crate::errors::input_err(
                "run_rimp2: orbitals= needs reference_energy= (the energy of the reference \
                 the orbitals belong to; total_energy is reference_energy + the correlation)",
            ))
        }
        (None, Some(_)) => {
            return Err(crate::errors::input_err(
                "run_rimp2: reference_energy= is read only with orbitals=",
            ))
        }
    };
    if !local {
        return Err(crate::errors::input_err(
            "run_rimp2: orbitals= is supported by the local model only; pass \
             local=\"amplitude-threshold\" with eps=",
        ));
    }
    let set: Vec<&str> = conflicts
        .iter()
        .filter(|(_, on)| *on)
        .map(|(n, _)| *n)
        .collect();
    if !set.is_empty() {
        return Err(crate::errors::input_err(format!(
            "run_rimp2: orbitals= replaces the reference SCF, so {} (which configure that \
             SCF) cannot be set with it",
            set.join(", ")
        )));
    }
    let energy = reference_energy.unwrap_or(f64::NAN);
    if !energy.is_finite() {
        return Err(crate::errors::input_err(
            "run_rimp2: reference_energy must be finite",
        ));
    }
    let c = c.as_array().to_owned();
    let e = e.as_array().to_vec();
    if c.ncols() != e.len() {
        return Err(crate::errors::input_err(format!(
            "run_rimp2: orbitals=(C, e) has {} columns of C but {} energies",
            c.ncols(),
            e.len()
        )));
    }
    if !c.iter().chain(e.iter()).all(|v| v.is_finite()) {
        return Err(crate::errors::input_err(
            "run_rimp2: orbitals=(C, e) contains NaN or inf",
        ));
    }
    if e.windows(2).any(|w| w[1] < w[0]) {
        return Err(crate::errors::input_err(
            "run_rimp2: orbitals=(C, e) energies must be ascending (occupied first, as an \
             SCF orders them)",
        ));
    }
    Ok(Some(SuppliedOrbitals { c, e, energy }))
}

impl SuppliedOrbitals {
    /// The closed-shell reference the local driver reads: these orbitals,
    /// the lowest nelec/2 occupied, density 2 C_o C_o^T and Fock
    /// S C diag(e) C^T S (so the orbitals are its canonical eigenvectors).
    /// Refuses orbitals that are not (nbf, k) with k >= nocc, or not
    /// orthonormal in the AO metric.
    fn into_reference(self, sys: &PreparedSystem) -> PyResult<ScfResult> {
        let nbf = sys.basis().nbasis();
        let nelec = sys.mol().nelec().max(0) as usize;
        let nocc = nelec / 2;
        let Self { c, e, energy } = self;
        if c.nrows() != nbf || c.ncols() < nocc.max(1) {
            return Err(crate::errors::input_err(format!(
                "run_rimp2: orbitals=(C, e) has C of shape {:?}; expected ({nbf}, k) with \
                 k >= nocc = {nocc}",
                c.dim()
            )));
        }
        let s = ferric_integrals::oneelectron::overlap(sys.basis());
        let sc = s.dot(&c);
        let mut dev = 0.0f64;
        for (idx, v) in c.t().dot(&sc).indexed_iter() {
            let want = if idx.0 == idx.1 { 1.0 } else { 0.0 };
            dev = dev.max((v - want).abs());
        }
        if dev > SUPPLIED_ORTHONORMALITY_TOL {
            return Err(crate::errors::input_err(format!(
                "run_rimp2: orbitals=(C, e) are not orthonormal in the AO metric \
                 (max |C^T S C - I| = {dev:.3e} > {SUPPLIED_ORTHONORMALITY_TOL:.0e})"
            )));
        }
        let co = c.slice(ndarray::s![.., ..nocc]);
        let density_alpha = co.dot(&co.t());
        let sce = &sc * &ndarray::Array1::from(e.clone());
        let fock_alpha = sce.dot(&sc.t());
        Ok(ScfResult {
            pcm: None,
            xc_grids: None,
            spin: ferric_scf::Spin::Restricted,
            energy,
            density_total: &density_alpha * 2.0,
            density_alpha,
            density_beta: None,
            mos_alpha: c,
            mos_beta: None,
            eps_alpha: e,
            eps_beta: None,
            fock_alpha,
            fock_beta: None,
            converged: true,
            exit: ferric_scf::result::ScfExit::Converged,
            iterations: 0,
            computed_quartets: 0,
            induced_dipoles: None,
            stability: None,
            stability_external: None,
            df_jk: None,
            rohf_spin_focks: None,
            xc: None,
            cosx_final: None,
            cosx_schedule: None,
            rsh_lr: None,
            convergence: None,
            guess_basis: None,
            precision: Default::default(),
            relativistic: None,
        })
    }
}

/// The reference certificate of a run on supplied orbitals: ungraded, since
/// ferric neither solved nor checked the SCF they came from.
fn supplied_reference_certificate() -> ferric_core::certificate::Certificate {
    ferric_core::certificate::Certificate::ungraded("supplied-orbitals")
        .with_build(ferric_core::certificate::BuildStamp::new(
            ferric_build_info::VERSION,
            ferric_build_info::COMMIT,
            ferric_build_info::DIRTY,
        ))
        .warn(
            "reference orbitals, orbital energies and reference_energy were supplied by the \
             caller; ferric did not solve or check the SCF, and the Fock matrix is rebuilt \
             as S C diag(e) C^T S",
        )
}

/// `run_rimp2(local="amplitude-threshold", ...)`: the amplitude-threshold
/// local MP2 (`ferric_mp2::lmp2_amplitude`), or the integral-direct one
/// (`ferric_mp2::lmp2_direct`) with `integral_direct=True`. Closed-shell.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_rimp2_local(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: &PyBasisSet,
    frozen_core: Option<usize>,
    (rhf_config, jk): (&RhfConfig, &ferric_scf::scf_jk::ScfJk),
    memory_budget_gb: Option<f64>,
    kappa: Option<f64>,
    model: &ferric_cli::LocalModel,
    att_keys: Option<&ferric_cli::Mp2Cfg>,
    df_guess: &ferric_scf::ladder::DfGuessPlan,
    supplied: Option<SuppliedOrbitals>,
) -> PyResult<PyRiMp2Result> {
    use ferric_mp2::lmp2_amplitude::amplitude_lmp2_on;
    use ferric_mp2::lmp2_direct::amplitude_lmp2_direct_on;
    if mol.inner.multiplicity > 1 {
        return Err(crate::errors::input_err(format!(
            "run_rimp2: local=\"amplitude-threshold\" is closed-shell only (it localizes a \
             single restricted occupied space), but the molecule has multiplicity {}. Omit \
             local= for the exact unrestricted RI-MP2.",
            mol.inner.multiplicity
        )));
    }
    if let Some(k) = kappa {
        return Err(crate::errors::input_err(format!(
            "run_rimp2: kappa = {k} is not read by the local (amplitude-threshold) MP2; \
             kappa-regularized MP2 exists for the exact rimp2 only. Omit kappa or local=."
        )));
    }
    let op = local_correlation_operator(att_keys, model, &basis_set.inner.name)?;
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let supplied_ref = supplied.is_some();
    let rhf = match supplied {
        Some(o) => o.into_reference(&sys)?,
        None => sys
            .solve_rhf_reference(rhf_config, df_guess)
            .and_then(ScfResult::into_converged)
            .map_err(make_err)?,
    };
    let mol = sys.mol();
    let eps = model.eps[0];
    // The same builder as the CLI's `[local]` run (`LocalModel::rimp2_configs`).
    let (lcfg, dcfg) = model.rimp2_configs(
        frozen_core.unwrap_or(0),
        budget_bytes_from_gb(memory_budget_gb),
    );
    let (r, st) = match &dcfg {
        None => (
            amplitude_lmp2_on(&dfbs, op, &rhf, &lcfg).map_err(make_err)?,
            None,
        ),
        Some(dc) => {
            let (r, st) = amplitude_lmp2_direct_on(&dfbs, op, &rhf, &lcfg, dc).map_err(make_err)?;
            (r, Some(st))
        }
    };
    let cert = ferric_mp2::lmp2_certificate::Lmp2Certificate::new(
        &lcfg,
        dcfg.as_ref(),
        &r,
        &ferric_mp2::lmp2_certificate::SystemShape::new(mol, &basis_set.inner),
        &op,
    )
    .with_direct_stats(st.as_ref());
    let reference_cert = if supplied_ref {
        supplied_reference_certificate()
    } else {
        reference_certificate(mol, &rhf, rhf_config, &basis_set.inner)
    };
    let mut certificate_data =
        ferric_mp2::certificate::local_rimp2_certificate(&cert, &reference_cert);
    if op.kind != ferric_integrals::operator::OperatorKind::Coulomb {
        certificate_data = certificate_data
            .with_approximation("operator", ferric_scf::certificate::operator_label(&op));
    }
    let d = local_dict(
        py,
        (eps, model.maps()),
        r.keep_fraction,
        model.direct.is_some(),
    )?;
    set_lmp2_counters(&d, &r, model.reference)?;
    set_certificate(py, &d, &cert)?;
    for (k, v) in r.virtual_space.fields(&r.timings) {
        set_cert_item(py, &d, k, &v)?;
    }
    d.set_item("localization", r.lambda_boys.localization.name())?;
    d.set_item("lambda_boys_sweeps", r.lambda_boys.sweeps)?;
    d.set_item("lambda_boys_max_grad", r.lambda_boys.max_grad)?;
    d.set_item("lambda_boys_newton_iters", r.lambda_boys.newton_iters)?;
    d.set_item("lambda_boys_newton_step", r.lambda_boys.newton_step)?;
    d.set_item("lambda_boys_t_s", r.lambda_boys.t_s)?;
    d.set_item(
        "boys_maximum_unconfirmed",
        r.lambda_boys.maximum_unconfirmed,
    )?;
    if let Some(st) = st {
        d.set_item("n_pairs_gated", r.n_pairs_gated)?;
        set_direct_stats(&d, &st)?;
    }
    Ok(PyRiMp2Result {
        total_energy: r.e_total,
        rhf_energy: rhf.energy,
        mp2_corr: r.e_corr,
        e_singles: None,
        reference: if supplied_ref { "supplied" } else { "RHF" }.to_string(),
        local: Some(d.unbind()),
        scf_jk: jk.mode.as_str().to_string(),
        jk_label: jk.label(rhf_config.k_builder),
        jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
        // The local model's energy is its own CPU f64 kernel, not
        // `rimp2-energy`: nothing in it can run mixed.
        precision_rec: ferric_core::gpu::provenance::PrecisionRecord::f64(),
        scf_precision_rec: rhf.precision.clone(),
        certificate_data,
        gradient_data: None,
        f12_correction: None,
        f12_doubles: None,
        f12_singles: None,
        f12_coupling: None,
        f12_gamma: None,
    })
}

/// Build an `AmplitudeDrpaConfig` from the shared `run_drpa`/`run_drpa_scan`
/// kwargs. Unset `diis` and `eps_rtol_factor` are those of
/// [`AmplitudeDrpaConfig::accelerated`], as in the CLI; the library's own
/// `Default` keeps the plain damped iteration. `diis=0` maps to `None` (disables
/// DIIS); `eps_rtol_factor=0.0` maps to `None` (disables the eps-link,
/// which is also the eps=0 behavior regardless — see the Rust doc).
pub(crate) fn drpa_config(
    eps: Option<f64>,
    maps: Option<&ferric_cli::LocalModel>,
    frozen_core: Option<usize>,
    memory_budget_gb: Option<f64>,
    compute_reference: bool,
    diis: Option<usize>,
    eps_rtol_factor: Option<f64>,
) -> ferric_mp2::drpa_amplitude::AmplitudeDrpaConfig {
    use ferric_mp2::drpa_amplitude::AmplitudeDrpaConfig;
    let d = AmplitudeDrpaConfig::accelerated();
    // The exact method (eps = 0) drops nothing, so its orbitals are plain Boys.
    let (switch_ratio, fock_screen, lambda_boys) = maps
        .map_or((1.0, None, ferric_mo::boys::LAMBDA_BOYS_PLAIN), |m| {
            (m.switch_ratio, m.fock_screen, m.lambda_boys)
        });
    let localization = maps.map_or_else(Default::default, |m| m.localization);
    AmplitudeDrpaConfig {
        memory_ceiling_bytes: budget_bytes_from_gb(memory_budget_gb),
        // The caller always resolves eps (0.0 for the exact method): there is
        // no default threshold.
        eps: eps.unwrap_or(0.0),
        switch_ratio,
        fock_screen,
        lambda_boys,
        localization,
        frozen_core: frozen_core.unwrap_or(0),
        eri3_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        compute_reference,
        diis: match diis {
            Some(0) => None,
            Some(n) => Some(n),
            None => d.diis,
        },
        eps_rtol_factor: match eps_rtol_factor {
            Some(c) => (c != 0.0).then_some(c),
            None => d.eps_rtol_factor,
        },
        ..d
    }
}

/// `e_corr_plasmon_canonical` is `None` unless the (opt-in) reference was
/// computed — the same Optional-float convention as the result classes'
/// `Option<f64>` getters, never a NaN.
pub(crate) fn drpa_result_to_dict(
    py: Python<'_>,
    r: &ferric_mp2::drpa_amplitude::AmplitudeDrpaResult,
    rhf_energy: f64,
    compute_reference: bool,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let d = pyo3::types::PyDict::new(py);
    d.set_item("e_corr", r.e_corr)?;
    d.set_item(
        "e_corr_plasmon_canonical",
        compute_reference.then_some(r.e_corr_plasmon_canonical),
    )?;
    d.set_item("total_energy", r.e_total)?;
    d.set_item("rhf_energy", rhf_energy)?;
    d.set_item("keep_fraction", r.keep_fraction)?;
    d.set_item("pair_fraction", r.pair_fraction)?;
    d.set_item("iterations", r.iterations)?;
    d.set_item("relres", r.relres)?;
    d.set_item("converged", r.converged)?;
    d.set_item("diis_storage", r.diis_tier.map(|t| t.as_str()))?;
    Ok(d.into())
}

/// Direct RPA correlation (dRPA@HF) by the drCCD Riccati solve on localized
/// orbitals (proof notebook 12). Closed-shell.
///
/// EXACT by default: the Riccati solve with nothing truncated (eps = 0),
/// anchored to the canonical semicanonicalized plasmon formula. Riccati,
/// plasmon and the frequency integral (`run_rpa`) are
/// algorithms for the same exact dRPA. The exact path holds an `no^3 nv^2`
/// ring-product plan, so a run that cannot fit the memory budget raises
/// `MemoryError` BEFORE the SCF and points at `run_rpa`.
///
/// `local="amplitude-threshold"` with `eps=` (required; no default) runs the
/// amplitude-threshold dRPA: a ~linear, one-sided threshold error (dRPA is
/// non-variational). `compute_reference=True` (local only) adds the canonical
/// plasmon reference (a dense eigensolve over a global B) as
/// `e_corr_plasmon_canonical`; otherwise that key is None.
///
/// `diis` (default 8): Pulay/DIIS subspace size accelerating the Riccati
/// fixed point; `diis=0` disables it. `eps_rtol_factor` (local only, default
/// 0.003) links the stopping tolerance to eps (effective rtol =
/// max(1e-12, eps_rtol_factor*eps/switch_ratio)); `0.0` disables it. It is a no-op at
/// eps = 0, so it is a ValueError on the exact method. Both knobs change
/// which point on the same truncated-equation solution manifold is returned,
/// calibrated to stay within ~10% of eps's own truncation error.
///
/// Returns a dict: e_corr, e_corr_plasmon_canonical, total_energy,
/// rhf_energy, keep_fraction, pair_fraction, iterations, relres, converged,
/// diis_storage ("memory" or "disk", None without DIIS) and `local` (None for the exact method, else scheme/eps/switch_ratio/
/// keep_fraction/integral_direct).
///
/// `switch_ratio` (local only, default 2): the cutoff is smooth. Integrals from
/// `eps` on are whole, those up to `eps / switch_ratio` are dropped, and in
/// between the weight rises smoothly, so the energy has no steps as atoms move.
/// 1 is the sharp mask.
/// `fock_screen` (local only, default true) also keeps an element whose integral
/// is small and whose amplitude is large through the Fock matrix, as in `run_rimp2`.
/// `lambda_boys` (Bohr^2/Ha^2, local only, default 10) is the weight of the orbital
/// energies in the occupied localization, as in `run_rimp2`; 0 is plain Boys.
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule; the amplitude solver leaves the core
/// it replaces out of the minimal basis that defines its valence virtuals.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, frozen_core=None, k_builder=None, memory_budget_gb=None, local=None, eps=None, compute_reference=None, diis=None, eps_rtol_factor=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None, switch_ratio=None, fock_screen=None, lambda_boys=None, localization=None, integral_direct=None, aux_radius=None, virt_radius=None, ao_tail=None, schwarz_skip=None, gate_cal=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_drpa(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    local: Option<String>,
    eps: Option<f64>,
    compute_reference: Option<bool>,
    diis: Option<usize>,
    eps_rtol_factor: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    scf_ri_k_local: Option<f64>,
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
) -> PyResult<Py<pyo3::types::PyDict>> {
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set("run_drpa", auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let reference_file = ReferenceFile::new(
        "run_drpa",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let (model, direct) = local_model_and_route(
        "run_drpa",
        ferric_cli::LocalCfg {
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
    )?;
    if model.is_none() && eps_rtol_factor.is_some() {
        return Err(crate::errors::input_err(
            "run_drpa: eps_rtol_factor links the stopping tolerance to eps and is a no-op at \
             eps = 0, i.e. on the exact method; pass it only with local=\"amplitude-threshold\"",
        ));
    }
    let (eps, compute_reference) = match &model {
        None => (0.0, false),
        Some(m) => (m.eps[0], m.reference),
    };
    let sys = prepare(py, mol, basis_set)?;
    let (mol, prep) = (sys.mol(), sys.basis());
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let cfg = drpa_config(
        Some(eps),
        model.as_ref(),
        frozen_core,
        memory_budget_gb,
        compute_reference,
        diis,
        eps_rtol_factor,
    );
    drpa_preflight((mol, prep.nbasis(), dfbs.basis().nbasis()), &cfg, &direct)?;
    let (rhf, read_from) = local_rhf_reference(
        &sys,
        k_builder,
        memory_budget_gb,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
        ("run_drpa", scf_df_guess),
        reference_file.as_ref(),
    )?;
    let r = drpa_local_solve(&dfbs, &rhf, &cfg, &direct)?;
    let d = drpa_result_to_dict(py, &r, rhf.energy, compute_reference)?;
    let local = |m: &ferric_cli::LocalModel| {
        local_dict(py, (eps, m.maps()), r.keep_fraction, direct.is_some())
    };
    let local_v = model.as_ref().map(local).transpose()?;
    let certificate = ferric_mp2::certificate::drpa_certificate(
        &with_read_route(
            reference_certificate(
                mol,
                &rhf,
                &rhf_config_conv(
                    k_builder,
                    budget_bytes_from_gb(memory_budget_gb),
                    ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv)
                        .ri_k_local(scf_ri_k_local),
                )?,
                &basis_set.inner,
            ),
            read_from,
        ),
        &auxbasis.inner.name,
        cfg.frozen_core,
        &Operator::coulomb(),
        model.as_ref().map(|_| (eps, r.keep_fraction)),
        direct.as_ref().map(|(d, _)| d),
        r.converged,
        r.iterations,
        r.relres,
    );
    let certificate = match &model {
        Some(m) => {
            ferric_mp2::certificate::with_localization(certificate, &m.maps(), &r.lambda_boys)
        }
        None => certificate,
    };
    d.bind(py).set_item("local", local_v)?;
    d.bind(py)
        .set_item("certificate", certificate_dict(py, &certificate)?)?;
    Ok(d)
}

/// The amplitude-threshold (LOCAL) dRPA over a LIST of eps values — an
/// eps scan of the local scheme by definition, so it takes no `local=`
/// kwarg; each point is `run_drpa(..., local="amplitude-threshold", eps=e)`.
/// Reuses ONE
/// RHF solve + ONE localized-basis assembly (RHF, Boys localization,
/// VV-HV, Fock blocks, unwhitened RI B — everything eps-INDEPENDENT)
/// across every point; only the eps-dependent ragged assembly + Riccati
/// solve reruns per eps. Returns a list of dicts, each with the SAME keys
/// as `run_drpa`, plus `wall_s` (that point's ragged-assembly+solve wall
/// time) and `prefix_wall_s` (the ONE shared RHF+localization+assembly
/// wall time, repeated on every dict for convenience — it is not
/// re-paid per point). Per-point energies are byte-identical (<1e-12) to
/// calling `run_drpa` separately at each eps with the same kwargs.
/// `switch_ratio`, `fock_screen` and `lambda_boys` are those of `run_drpa`, the same for every point.
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule; the amplitude solver leaves the core
/// it replaces out of the minimal basis that defines its valence virtuals.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis, eps_list, frozen_core=None, k_builder=None, memory_budget_gb=None, compute_reference=None, diis=None, eps_rtol_factor=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, scf_ri_k_local=None, switch_ratio=None, fock_screen=None, lambda_boys=None, localization=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_drpa_scan(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    eps_list: Vec<f64>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    compute_reference: Option<bool>,
    diis: Option<usize>,
    eps_rtol_factor: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_df_guess: Option<bool>,
    scf_ri_k_local: Option<f64>,
    switch_ratio: Option<f64>,
    fock_screen: Option<bool>,
    lambda_boys: Option<f64>,
    localization: Option<String>,
) -> PyResult<Py<pyo3::types::PyList>> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_drpa_scan",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    use ferric_mp2::drpa_amplitude::amplitude_drpa_scan_timed_on;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    // The same eps_sweep rules as the CLI's [local] eps_sweep (non-empty,
    // finite, >= 0); the points are evaluated in the order given.
    let model = local_model_from_kwargs(
        "run_drpa_scan",
        ferric_cli::LocalCfg {
            scheme: Some("amplitude-threshold".to_string()),
            eps_sweep: Some(eps_list.clone()),
            switch_ratio,
            fock_screen,
            lambda_boys,
            localization,
            ..Default::default()
        },
    )?;
    // Opt-in: `None` (the default) and `False` both skip the N^5 reference.
    let compute_reference = compute_reference.unwrap_or(false);
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let rhf_config = rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    let df_guess =
        crate::scf::reference_plan("run_drpa_scan", scf_df_guess, &rhf_config, sys.mol())?;
    let rhf = sys
        .solve_rhf_reference(&rhf_config, &df_guess)
        .and_then(ScfResult::into_converged)
        .map_err(make_err)?;
    let mol = sys.mol();
    let base_cfg = drpa_config(
        None,
        model.as_ref(),
        frozen_core,
        memory_budget_gb,
        compute_reference,
        diis,
        eps_rtol_factor,
    );
    let (results, prefix_wall_s, per_point_walls) =
        amplitude_drpa_scan_timed_on(&dfbs, &rhf, &base_cfg, &eps_list).map_err(make_err)?;
    let out = pyo3::types::PyList::empty(py);
    let scf_certificate = reference_certificate(
        mol,
        &rhf,
        &rhf_config_budgeted(k_builder, budget_bytes_from_gb(memory_budget_gb))?,
        &basis_set.inner,
    );
    let maps = base_cfg.maps();
    for ((r, eps), wall_s) in results.iter().zip(&eps_list).zip(&per_point_walls) {
        let d = drpa_result_to_dict(py, r, rhf.energy, compute_reference)?;
        let d_ref = d.bind(py);
        d_ref.set_item("eps", *eps)?;
        d_ref.set_item(
            "local",
            local_dict(py, (*eps, maps), r.keep_fraction, false)?,
        )?;
        // Same builder as `run_drpa(local=..., eps=...)` at this point.
        let certificate = ferric_mp2::certificate::drpa_certificate(
            &scf_certificate,
            &auxbasis.inner.name,
            frozen_core.unwrap_or(0),
            &Operator::coulomb(),
            Some((*eps, r.keep_fraction)),
            None,
            r.converged,
            r.iterations,
            r.relres,
        );
        let certificate =
            ferric_mp2::certificate::with_localization(certificate, &maps, &r.lambda_boys);
        d_ref.set_item("certificate", certificate_dict(py, &certificate)?)?;
        d_ref.set_item("wall_s", *wall_s)?;
        d_ref.set_item("prefix_wall_s", prefix_wall_s)?;
        out.append(d_ref)?;
    }
    Ok(out.into())
}

/// Linearized ladder CCD on an RHF reference, or on a UHF one for an open-shell molecule. `variant`:
/// `"hh"` (default, LinLCCD(hh)), `"drivers-only"` (no ladder; reproduces
/// RI-MP2) or `"full"` (hh + pp ladders; the pp ladder through the CCSD
/// packed-pair machinery) — the CLI's `[mp2] linlccd_variant` spellings,
/// parsed by the same strict parser.
///
/// Canonical by default: the closed-shell spin-adapted RI
/// `ferric_cc::linlccd::linlccd` (the CLI `linlccd` with `[mp2]
/// linlccd_integrals = "ri"`; the exact-integral route is CLI/library only).
/// `local="amplitude-threshold"` with `eps=` (required; no default) runs the
/// amplitude-threshold LinLCCD in the localized basis; `eps=0` reproduces the
/// exact method of the same variant. `compute_reference=True` (local only)
/// also runs the exact LinLCCD and reports it as `local["e_corr_exact"]`.
///
/// An open-shell molecule (multiplicity > 1) runs the spin-blocked RI solver
/// `ferric_cc::linlccd_u::u_linlccd_on` on a UHF reference: `variant` `"hh"` or
/// `"drivers-only"` (the two with an independent PySCF/numpy reference test; `"full"` is refused),
/// canonical RI only (`local=` is refused), the memory plan checked before the SCF, and a
/// reference that is not converged UHF (ROHF, Kohn-Sham orbitals) refused by name. `rhf_energy` is
/// then the UHF energy.
///
/// Returns a dict: e_corr, total_energy, rhf_energy, reference ("rhf" or "uhf"), variant, and
/// `local` (None for the exact method, else scheme/eps/switch_ratio/keep_fraction/integral_direct
/// plus cg_iterations, converged, e_corr_exact and pp_factors: "memory", "disk" or None).
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` solves.
/// `local="amplitude-threshold"` leaves the core an ECP replaces out of the minimal basis that
/// defines its valence virtuals.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
/// `switch_ratio` (local only, default 2) is the width of the smooth cutoff, as in `run_drpa`.
/// `fock_screen` (local only, default true) and `lambda_boys` (local only, default 10) as in `run_drpa`.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, variant=None, local=None, eps=None, compute_reference=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None, switch_ratio=None, fock_screen=None, lambda_boys=None, localization=None, integral_direct=None, aux_radius=None, virt_radius=None, ao_tail=None, schwarz_skip=None, gate_cal=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_linlccd(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    variant: Option<&str>,
    local: Option<String>,
    eps: Option<f64>,
    compute_reference: Option<bool>,
    frozen_core: Option<FrozenCoreArg>,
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
    scf_ri_k_local: Option<f64>,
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
) -> PyResult<Py<pyo3::types::PyDict>> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_linlccd",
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
        "run_linlccd",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    use ferric_cc::linlccd::{linlccd_on, LadderVariant};
    use ferric_cc::linlccd_amplitude::AmplitudeLinLccdConfig;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let var = match variant {
        None => LadderVariant::Hh,
        Some(v) => LadderVariant::parse_config_str(v)
            .map_err(|e| crate::errors::input_err_msg(&e, format!("run_linlccd: variant: {e}")))?,
    };
    let (model, direct) = local_model_and_route(
        "run_linlccd",
        ferric_cli::LocalCfg {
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
    )?;
    let open_shell = mol.inner.multiplicity > 1;
    if open_shell {
        // The open-shell LinLCCD is the canonical RI solver on a UHF
        // reference, for the variants with an independent reference test.
        // Every refusal comes before the SCF.
        if model.is_some() {
            return Err(crate::errors::input_err(format!(
                "run_linlccd: local= is closed-shell only (it localizes one restricted occupied \
                 space), but the molecule has multiplicity {}",
                mol.inner.multiplicity
            )));
        }
        ferric_cc::linlccd_u::check_exposed_variant(var)
            .map_err(|e| crate::errors::input_err(format!("run_linlccd: {e}")))?;
    }
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let mol = sys.mol();
    if open_shell {
        return run_u_linlccd_dict(
            py,
            (&sys, &dfbs, basis_set, auxbasis),
            var,
            frozen_core.unwrap_or(0),
            (k_builder, memory_budget_gb),
            (
                ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv),
                scf_df_guess,
            ),
            reference_file.as_ref(),
        );
    }
    let (rhf, read_from) = local_rhf_reference(
        &sys,
        k_builder,
        memory_budget_gb,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
        ("run_linlccd", scf_df_guess),
        reference_file.as_ref(),
    )?;
    let fc = frozen_core.unwrap_or(0);
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let exact = |var: LadderVariant| -> PyResult<f64> {
        let cc = linlccd_on(
            &dfbs,
            &rhf,
            &ferric_cc::CcConfig {
                frozen_core: fc,
                memory_budget_bytes: budget,
                ..Default::default()
            },
            var,
        )
        .map_err(make_err)?;
        Ok(cc.correlation_energy)
    };
    let d = pyo3::types::PyDict::new(py);
    let mut local_cert = None;
    let mut cg_converged = true;
    let mut lambda_boys = Default::default();
    let e_corr = match &model {
        None => {
            let e = exact(var)?;
            d.set_item("local", py.None())?;
            e
        }
        Some(m) => {
            let eps = m.eps[0];
            let lcfg = AmplitudeLinLccdConfig {
                eps,
                switch_ratio: m.switch_ratio,
                fock_screen: m.fock_screen,
                lambda_boys: m.lambda_boys,
                localization: m.localization,
                frozen_core: fc,
                eri3_budget_bytes: budget,
                ..Default::default()
            };
            let r = linlccd_local_solve(&dfbs, &rhf, lcfg, &direct, var)?;
            local_cert = Some((eps, r.keep_fraction));
            cg_converged = r.cg_converged;
            lambda_boys = r.lambda_boys;
            let e_ref = if m.reference { Some(exact(var)?) } else { None };
            let how = (direct.is_some(), e_ref);
            d.set_item("local", linlccd_dict(py, (eps, m.maps()), &r, how)?)?;
            r.e_corr
        }
    };
    d.set_item("e_corr", e_corr)?;
    d.set_item("total_energy", rhf.energy + e_corr)?;
    d.set_item("rhf_energy", rhf.energy)?;
    d.set_item("reference", "rhf")?;
    d.set_item("variant", var.as_str())?;
    let certificate = ferric_cc::certificate::linlccd_certificate(
        &with_read_route(
            reference_certificate(
                mol,
                &rhf,
                &rhf_config_conv(
                    k_builder,
                    budget,
                    ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv)
                        .ri_k_local(scf_ri_k_local),
                )?,
                &basis_set.inner,
            ),
            read_from,
        ),
        Some(&auxbasis.inner.name),
        fc,
        var,
        local_cert,
        direct.as_ref().map(|(d, _)| d),
        cg_converged,
    );
    let certificate = match &model {
        Some(m) => ferric_mp2::certificate::with_localization(certificate, &m.maps(), &lambda_boys),
        None => certificate,
    };
    d.set_item("certificate", certificate_dict(py, &certificate)?)?;
    Ok(d.into())
}

/// The open-shell branch of [`run_linlccd`]: `ferric_cc::linlccd_u::u_linlccd_on` on a UHF
/// reference, with its memory plan checked before the SCF. The dict has the closed-shell keys
/// (`local` is `None`; `rhf_energy` is the UHF energy) and `reference = "uhf"`.
fn run_u_linlccd_dict(
    py: Python<'_>,
    (sys, dfbs, basis_set, auxbasis): (
        &PreparedSystem,
        &ferric_scf::PreparedAux<'_>,
        &PyBasisSet,
        &PyBasisSet,
    ),
    var: ferric_cc::linlccd::LadderVariant,
    fc: usize,
    (k_builder, memory_budget_gb): (Option<&str>, Option<f64>),
    (conv, scf_df_guess): (ScfConv, Option<bool>),
    file: Option<&ReferenceFile>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let mol = sys.mol();
    let cc = ferric_cc::CcConfig {
        frozen_core: fc,
        memory_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        ..Default::default()
    };
    ferric_cc::linlccd_u::u_linlccd_preflight(
        mol,
        sys.basis().nbasis(),
        dfbs.basis().nbasis(),
        &cc,
        var,
        ferric_core::memory::resolve_budget_bytes(cc.memory_budget_bytes),
    )
    .map_err(make_err)?;
    let (uhf, scf_config, read_from) = uhf_reference(
        sys,
        k_builder,
        memory_budget_gb,
        conv,
        ("run_linlccd", scf_df_guess),
        file,
    )?;
    let e_corr = ferric_cc::linlccd_u::u_linlccd_on(dfbs, &uhf, &cc, var)
        .map_err(make_err)?
        .correlation_energy;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("local", py.None())?;
    d.set_item("e_corr", e_corr)?;
    d.set_item("total_energy", uhf.energy + e_corr)?;
    d.set_item("rhf_energy", uhf.energy)?;
    d.set_item("reference", "uhf")?;
    d.set_item("variant", var.as_str())?;
    let certificate = ferric_cc::certificate::linlccd_certificate(
        &with_read_route(
            reference_certificate(mol, &uhf, &scf_config, &basis_set.inner),
            read_from,
        ),
        Some(&auxbasis.inner.name),
        fc,
        var,
        None,
        None,
        true,
    );
    d.set_item("certificate", certificate_dict(py, &certificate)?)?;
    Ok(d.into())
}

/// Optimal (Baer/Kronik IP-based) tuning of the range-separation omega for
/// an RSH functional. Closed-shell neutral + doublet cation.
///
/// Returns a dict:
///
/// * `omega`, `j`, `converged` — the tuned omega (Bohr^-1), its Koopmans
///   residual J, and whether that is a root of J to within `omega_tol`: the
///   search met the tolerance and J changes sign over the evaluations.
/// * `search_warning` — `None` when `converged`, else the reason (no root in
///   the bracket, or `max_evals` spent). `omega` is still the evaluated omega
///   with the smallest |J|.
/// * `branch_warning` — `None`, or a string naming every omega whose cation
///   changed electronic state relative to its nearest evaluated neighbour.
///   When this is set the J curve was assembled from more than one state and
///   `omega` is not the tuned omega of either.
/// * `evals` — one dict per evaluation: `omega`, `eps_homo`, `ip`, `j`,
///   `e_neutral`, `e_cation`, `cation_iterations`, `neutral_iterations`,
///   `cation_s_squared`, `cation_spin_asymmetry`
///   (largest spin-population difference over symmetry-equivalent atoms; ~0
///   for a hole shared over equivalent centres, O(1) for a localized hole),
///   `seed` ("default" or "continued"), `seed_from_omega` (the omega continued
///   from, or `None`), and `branch_changed`.
///
/// `continuation` (default `False`) seeds each evaluation's neutral and cation
/// SCF from the converged orbitals of the NEAREST already-evaluated omega, so
/// a golden-section search — which visits omega out of order — keeps the
/// cation on one branch instead of re-solving it from the default guess at
/// every point. `False` reproduces independent per-omega solves exactly.
///
/// `branch_tol` (default 1e-7) is the largest change in cation spin
/// asymmetry still attributed to omega moving rather than to the cation
/// changing state; `0` or a negative value disables the check, in which case
/// `branch_changed` is `False` everywhere because nothing was CHECKED, not
/// because the states agreed.
///
/// `check_cation_stability` (default `True`) runs the UKS internal-stability
/// analysis on every cation. Each eval dict then carries `cation_lambda_min`
/// (lowest orbital-Hessian eigenvalue, Ha/rad^2, or `None`), `cation_stability`
/// (`"stable"`, `"unstable"`, `"marginal"`, `"indeterminate"`, `"not_analysed"`
/// or `"not_checked"`) and `cation_stability_skip` (the reason when not
/// analysed). A tuned omega whose cation is an internal SADDLE raises
/// `RuntimeError` naming omega and lambda_min: it is not a valid result. The
/// onset is a curvature change that no energy, <S^2> or population observable
/// can see. Functionals whose Hessian cannot be built (VV10, e.g. wB97X-V;
/// meta-GGA) are NOT analysed: every eval is `"not_analysed"`, a warning is
/// printed, `stability_warning` is set, and the returned omega is not
/// certified stable. `False` skips the analysis and reproduces the previous
/// results bit for bit.
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_dft` for the neutral molecule and `run_uks` for the cation solves.
///
/// `memory_budget_gb` (GiB) bounds every neutral and cation SCF as in `run_dft`.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, functional, omega_lo=None, omega_hi=None, omega_tol=None, max_evals=None, continuation=None, branch_tol=None, check_cation_stability=None, memory_budget_gb=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn tune_omega(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    functional: &str,
    omega_lo: Option<f64>,
    omega_hi: Option<f64>,
    omega_tol: Option<f64>,
    max_evals: Option<usize>,
    continuation: Option<bool>,
    branch_tol: Option<f64>,
    check_cation_stability: Option<bool>,
    memory_budget_gb: Option<f64>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    use ferric_scf::omega_tuning::{tune_omega as tune, OmegaTuneConfig};
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let mut defaults = OmegaTuneConfig::default();
    defaults.scf.three_index_budget_bytes = budget_bytes_from_gb(memory_budget_gb).unwrap_or(0);
    let cfg = OmegaTuneConfig {
        functional: functional.to_string(),
        omega_lo: omega_lo.unwrap_or(defaults.omega_lo),
        omega_hi: omega_hi.unwrap_or(defaults.omega_hi),
        omega_tol: omega_tol.unwrap_or(defaults.omega_tol),
        max_evals: max_evals.unwrap_or(defaults.max_evals),
        continuation: continuation.unwrap_or(defaults.continuation),
        // A non-positive tolerance is the documented "off" switch; anything
        // positive is taken literally rather than clamped, so a caller that
        // asks for an absurdly tight bar gets flags, not a silent default.
        branch_tol: match branch_tol {
            None => defaults.branch_tol,
            Some(t) if t > 0.0 => Some(t),
            Some(_) => None,
        },
        check_cation_stability: check_cation_stability.unwrap_or(defaults.check_cation_stability),
        ..defaults
    };
    let r = tune(sys.ctx(), sys.mol(), sys.basis(), sys.bounds(), &cfg).map_err(make_err)?;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("omega", r.omega)?;
    d.set_item("j", r.j)?;
    d.set_item("converged", r.converged)?;
    d.set_item("search_warning", r.search_warning.clone())?;
    d.set_item("branch_warning", r.branch_warning.clone())?;
    d.set_item("stability_warning", r.stability_warning.clone())?;
    let evals = pyo3::types::PyList::empty(py);
    for e in &r.evals {
        evals.append(omega_eval_dict(py, e)?)?;
    }
    d.set_item("evals", evals)?;
    Ok(d.into())
}

/// The cation-stability keys of an `OmegaEval` dict.
pub(crate) fn set_stability_items(
    item: &pyo3::Bound<'_, pyo3::types::PyDict>,
    cs: &ferric_scf::omega_tuning::CationStability,
) -> PyResult<()> {
    item.set_item("cation_stability", cs.label())?;
    item.set_item("cation_lambda_min", cs.lambda_min())?;
    item.set_item(
        "cation_stability_skip",
        match *cs {
            ferric_scf::omega_tuning::CationStability::NotAnalysed(sk) => Some(sk.reason()),
            _ => None,
        },
    )?;
    Ok(())
}

/// One `OmegaEval` as the dict `tune_omega` returns in its `evals` list.
pub(crate) fn omega_eval_dict<'py>(
    py: Python<'py>,
    e: &ferric_scf::omega_tuning::OmegaEval,
) -> PyResult<pyo3::Bound<'py, pyo3::types::PyDict>> {
    use ferric_scf::omega_tuning::OmegaSeed;
    let item = pyo3::types::PyDict::new(py);
    item.set_item("omega", e.omega)?;
    item.set_item("eps_homo", e.eps_homo)?;
    item.set_item("ip", e.ip_delta_scf)?;
    item.set_item("j", e.j)?;
    item.set_item("e_neutral", e.e_neutral)?;
    item.set_item("e_cation", e.e_cation)?;
    item.set_item("cation_s_squared", e.cation_s_squared)?;
    item.set_item("cation_spin_asymmetry", e.cation_spin_asymmetry)?;
    item.set_item("cation_iterations", e.cation_iterations)?;
    item.set_item("neutral_iterations", e.neutral_iterations)?;
    item.set_item("branch_changed", e.branch_changed)?;
    let (seed, from) = match e.seed {
        OmegaSeed::Default => ("default", None),
        OmegaSeed::Continued { from_omega } => ("continued", Some(from_omega)),
    };
    set_stability_items(&item, &e.cation_stability)?;
    item.set_item("seed", seed)?;
    item.set_item("seed_from_omega", from)?;
    Ok(item)
}

// ── OO-RI-MP2 (orbital-optimized) ──

#[pyclass(frozen)]
#[pyo3(name = "OoRiMp2Result")]
pub(crate) struct PyOoRiMp2Result {
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    #[pyo3(get)]
    pub(crate) hf_energy: f64,
    #[pyo3(get)]
    pub(crate) mp2_corr: f64,
    #[pyo3(get)]
    pub(crate) converged: bool,
    #[pyo3(get)]
    pub(crate) iterations: usize,
    #[pyo3(get)]
    pub(crate) grad_norm: f64,
    /// The reference the optimisation started from: "RHF", or "UHF" for an
    /// open-shell molecule.
    #[pyo3(get)]
    pub(crate) reference: String,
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
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
    /// `dE_total/dR` (natoms x 3, Hartree/Bohr) when solved with `with_gradient=True`.
    pub(crate) gradient_data: Option<Array2<f64>>,
}

stored_method_result!(PyOoRiMp2Result, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyOoRiMp2Result {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    /// Analytic nuclear gradient of `total_energy` as an (natoms, 3) array in
    /// Hartree/Bohr, rows in the Molecule's atom order; `None` unless the
    /// result came from `run_oo_rimp2(..., with_gradient=True)`.
    fn gradient<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.gradient_data
            .as_ref()
            .map(|g| PyArray2::from_array(py, g))
    }
    fn __repr__(&self) -> String {
        format!(
            "OoRiMp2Result(total_energy={:.10}, converged={}, iterations={})",
            self.total_energy, self.converged, self.iterations,
        )
    }
    fn __str__(&self) -> String {
        format!(
            "OO-RI-MP2 Total Energy: {:.10} Ha (HF: {:.10}, corr: {:.10}, converged: {}, {} iterations, grad_norm: {:.2e}) [SCF J/K: {}]",
            self.total_energy, self.hf_energy, self.mp2_corr, self.converged, self.iterations, self.grad_norm,
            self.jk_label,
        )
    }
}

/// Orbital-optimized RI-MP2: jointly minimizes E_HF + E_MP2 over orbital
/// rotations (level-shifted approximate Newton + DIIS + Cayley rotation).
/// Starts from a converged RHF reference, or for an open-shell molecule from
/// the UHF one `run_uhf` solves, whose two spins' orbitals are then rotated
/// independently (unrestricted OO-RI-MP2; energy only, `with_gradient=True`
/// raises). `reference` on the result says which ran.
/// `max_iter`/`grad_conv`/`level_shift`/`diis_size` control the orbital
/// rotation loop; the rest of `OoRiMp2Config` (energy_conv,
/// use_diis) stays at its library default, matching the CLI's `oo-rimp2`
/// arm which only threads `frozen_core` + `memory_budget_bytes` through.
/// `oo_max_iter` is the orbital-optimization iteration cap; the bare
/// `max_iter` is a deprecated alias of it. `scf_max_iter`, `scf_energy_conv`,
/// `scf_density_conv` control the internal reference RHF (names and defaults of
/// `run_rhf`'s `max_iter`, `energy_conv`, `density_conv`; 200, 1e-3, 1e-6).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` solves.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None, frozen_core=None, k_builder=None,
    max_iter=None, grad_conv=None, level_shift=None, diis_size=None,
    memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None,
    oo_max_iter=None, with_gradient=false, scf_eri=None, scf_df_guess=None, scf_ri_k_local=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_oo_rimp2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    max_iter: Option<usize>,
    grad_conv: Option<f64>,
    level_shift: Option<f64>,
    diis_size: Option<usize>,
    memory_budget_gb: Option<f64>,
    scf_jk: Option<&str>,
    jk_auxbasis: Option<&str>,
    scf_ri_j_precision: Option<&str>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    oo_max_iter: Option<usize>,
    with_gradient: bool,
    scf_eri: Option<&str>,
    scf_df_guess: Option<bool>,
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyOoRiMp2Result> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_oo_rimp2",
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
    let max_iter = alias_kwarg(
        py,
        "run_oo_rimp2",
        "max_iter",
        "oo_max_iter",
        max_iter,
        oo_max_iter,
    )?;
    let (mut rhf_config, jk) = mp2_reference_config(
        "run_oo_rimp2",
        &basis_set.inner.name,
        k_builder,
        memory_budget_gb,
        scf_jk,
        jk_auxbasis,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
        scf_ri_j_precision,
    )?;
    rhf_config.eri = crate::scf::parse_eri(scf_eri)?;
    // OO-MP2 rebuilds J/K at every orbital step (and takes its HF energy
    // from those builds) on the reference's route: four-centre, or RI-JK on
    // the reference's own fits. RIJCOSX has no OO route, so it would change
    // only the starting orbitals: refused, never echoed as if honoured.
    jk.require_exact_or_rijk(
        ferric_scf::scf_jk::ScfJkKeys::PYTHON,
        ferric_scf::scf_jk::OO_BUILDS_EXACT_OR_RIJK,
    )
    .map_err(|e| crate::errors::input_err(format!("run_oo_rimp2: {e}")))?;
    let open_shell = mol.inner.multiplicity > 1;
    if with_gradient && open_shell {
        return Err(crate::errors::input_err(
            "run_oo_rimp2: with_gradient=True is closed-shell only: there is no unrestricted \
             OO-MP2 nuclear gradient",
        ));
    }
    if with_gradient && frozen_core.unwrap_or(0) > 0 {
        return Err(crate::errors::input_err(
            "run_oo_rimp2: with_gradient=True needs frozen_core=0: the core-active and \
             core-virtual rotations are not optimised, so the zero-response OO-MP2 gradient is \
             not the derivative of the frozen-core energy. Pass 0 or \"none\" -- \
             frozen_core=\"auto\" is nonzero for every molecule heavier than helium",
        ));
    }
    // A gradient is a geometry task.
    let rhf_config = if with_gradient {
        rhf_config.for_geometry_task()
    } else {
        rhf_config
    };
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let (mol, op) = (sys.mol(), sys.op());
    let preflight = if open_shell {
        ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_preflight
    } else {
        ferric_mp2::oo_rimp2::oo_ri_mp2_preflight
    };
    preflight(
        mol,
        ferric_scf::lindep::retained_orbitals(sys.basis()).map_err(make_err)?,
        dfbs.basis().nbasis(),
        frozen_core.unwrap_or(0),
        ferric_core::memory::resolve_budget_bytes(budget_bytes_from_gb(memory_budget_gb)),
    )
    .map_err(make_err)?;
    let df_guess =
        crate::scf::reference_plan("run_oo_rimp2", scf_df_guess, &rhf_config, sys.mol())?;
    let (scf, _) = solve_reference(None, &sys, &rhf_config, &df_guess)?;
    // Orbital-rotation loop knobs default to OoRiMp2Config::default() (same
    // library default the CLI's oo-rimp2 arm uses); frozen_core/memory_budget
    // follow the run_rimp2 convention.
    let default_cfg = OoRiMp2Config::default();
    let cfg = OoRiMp2Config {
        max_iter: max_iter.unwrap_or(default_cfg.max_iter),
        grad_conv: grad_conv.unwrap_or(default_cfg.grad_conv),
        level_shift: level_shift.unwrap_or(default_cfg.level_shift),
        diis_size: diis_size.unwrap_or(default_cfg.diis_size),
        frozen_core: frozen_core.unwrap_or(0),
        memory_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        ..default_cfg
    };
    // This entry point takes no point charges or field, hence `ext = None`.
    let (r, gradient_data) = if open_shell {
        (run_u_oo_rimp2(&dfbs, &scf, &cfg)?, None)
    } else {
        let r = oo_ri_mp2_on(&dfbs, &scf, &cfg, None).map_err(make_err)?;
        let gradient = with_gradient
            .then(|| oo_rimp2_gradient(py, &dfbs, &r))
            .transpose()?;
        let summary = OoSummary {
            total_energy: r.total_energy,
            hf_energy: r.hf_energy,
            mp2_corr: r.mp2_corr,
            converged: r.converged,
            iterations: r.iterations,
            grad_norm: r.grad_norm,
        };
        (summary, gradient)
    };
    let certificate_data = ferric_mp2::certificate::oo_rimp2_certificate(
        &reference_certificate(mol, &scf, &rhf_config, &basis_set.inner),
        &auxbasis.inner.name,
        cfg.frozen_core,
        &op,
        r.converged,
        r.iterations,
        r.grad_norm,
    );
    Ok(PyOoRiMp2Result {
        total_energy: r.total_energy,
        hf_energy: r.hf_energy,
        mp2_corr: r.mp2_corr,
        converged: r.converged,
        iterations: r.iterations,
        grad_norm: r.grad_norm,
        reference: reference_name(&scf),
        scf_jk: jk.mode.as_str().to_string(),
        jk_label: jk.label(rhf_config.k_builder),
        jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
        certificate_data,
        gradient_data,
    })
}

/// What `run_oo_rimp2` reports of either orbital optimisation.
struct OoSummary {
    total_energy: f64,
    hf_energy: f64,
    mp2_corr: f64,
    converged: bool,
    iterations: usize,
    grad_norm: f64,
}

/// `run_oo_rimp2` on an open-shell molecule: unrestricted OO-RI-MP2 from the
/// UHF reference (`ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_on`, the CLI's
/// `oo-rimp2` on an open shell) with the closed-shell call's settings.
fn run_u_oo_rimp2(
    dfbs: &PreparedAux<'_>,
    uhf: &ScfResult,
    cfg: &OoRiMp2Config,
) -> PyResult<OoSummary> {
    let cfg = ferric_mp2::u_oo_rimp2::UOoRiMp2Config {
        max_iter: cfg.max_iter,
        grad_conv: cfg.grad_conv,
        level_shift: cfg.level_shift,
        diis_size: cfg.diis_size,
        frozen_core: cfg.frozen_core,
        memory_budget_bytes: cfg.memory_budget_bytes,
        ..Default::default()
    };
    let r = ferric_mp2::u_oo_rimp2::u_oo_ri_mp2_on(dfbs, uhf, &cfg, None).map_err(make_err)?;
    Ok(OoSummary {
        total_energy: r.total_energy,
        hf_energy: r.hf_energy,
        mp2_corr: r.mp2_corr,
        converged: r.converged,
        iterations: r.iterations,
        grad_norm: r.grad_norm,
    })
}

/// The analytic OO-RI-MP2 gradient of a converged orbital optimisation
/// (`ferric_mp2::oo_rimp2_gradient::oo_ri_mp2_gradient`, all electrons
/// correlated). It assumes a stationary point of the OO-MP2 energy, so an
/// unconverged loop raises; its accuracy follows `grad_conv`.
pub(crate) fn oo_rimp2_gradient(
    py: Python<'_>,
    dfbs: &PreparedAux<'_>,
    r: &ferric_mp2::oo_rimp2::OoRiMp2Result,
) -> PyResult<Array2<f64>> {
    if !r.converged {
        return Err(crate::errors::raise(
            crate::errors::Kind::Convergence,
            format!(
                "run_oo_rimp2: with_gradient=True: the orbital optimisation did not converge \
             ({} iterations, orbital gradient norm {:.2e}); the zero-response gradient holds only \
             at a stationary point. Raise oo_max_iter or loosen grad_conv",
                r.iterations, r.grad_norm
            ),
        ));
    }
    py.detach(|| ferric_mp2::oo_rimp2_gradient::oo_ri_mp2_gradient_on(dfbs, r, 0, None))
        .map_err(make_err)
}

// ── MP3 (spin-orbital, via einsum!) ──

#[pyclass(frozen)]
#[pyo3(name = "Mp3Result")]
pub(crate) struct PyMp3Result {
    #[pyo3(get)]
    pub(crate) e_hf: f64,
    #[pyo3(get)]
    pub(crate) e_mp2: f64,
    #[pyo3(get)]
    pub(crate) e_mp3: f64,
    #[pyo3(get)]
    pub(crate) e_corr: f64,
    #[pyo3(get)]
    pub(crate) e_total: f64,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

stored_method_result!(PyMp3Result, total_energy: e_total, certificate: certificate_data);

#[pymethods]
impl PyMp3Result {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    fn __repr__(&self) -> String {
        format!(
            "Mp3Result(e_total={:.10}, e_corr={:.10})",
            self.e_total, self.e_corr
        )
    }
    fn __str__(&self) -> String {
        format!(
            "MP3 Total Energy: {:.10} Ha (HF: {:.10}, MP2: {:.10}, MP3: {:.10})",
            self.e_total, self.e_hf, self.e_mp2, self.e_mp3,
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
/// An open-shell molecule (multiplicity > 1) runs the spin-blocked RI U-MP3 on a UHF reference
/// (`ferric_mp2::u_mp3::u_mp3_on`; `e_hf` is then the UHF energy). Its memory plan is checked
/// before the SCF, and the reference is always converged UHF: ROHF and Kohn-Sham orbitals are
/// refused by name.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mp3(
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
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyMp3Result> {
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set("run_mp3", auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let reference_file = ReferenceFile::new(
        "run_mp3",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let op = Operator::coulomb();
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    if sys.mol().multiplicity > 1 {
        // Open shell: the spin-blocked U-MP3 on a UHF reference, the CLI's
        // route (`ferric_mp2::u_mp3::u_mp3_on`, which refuses a reference that
        // is not a converged UHF one). Its memory plan comes before the SCF.
        let fc = frozen_core.unwrap_or(0);
        ferric_mp2::u_mp3::u_mp3_preflight(
            sys.mol(),
            sys.basis().nbasis(),
            dfbs.basis().nbasis(),
            fc,
            false,
            ferric_core::memory::resolve_budget_bytes(budget),
        )
        .map_err(make_err)?;
        let (uhf, scf_config, read_from) = uhf_reference(
            &sys,
            k_builder,
            memory_budget_gb,
            ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv),
            ("run_mp3", scf_df_guess),
            reference_file.as_ref(),
        )?;
        let r = ferric_mp2::u_mp3::u_mp3_on(
            &dfbs,
            &uhf,
            &ferric_mp2::u_mp3::UMp3Config {
                frozen_core: fc,
                memory_budget_bytes: budget,
            },
        )
        .map_err(make_err)?;
        return Ok(PyMp3Result {
            e_hf: r.e_ref,
            e_mp2: r.e2.total(),
            e_mp3: r.e3.total(),
            e_corr: r.e_corr(),
            e_total: r.e_total,
            certificate_data: ferric_mp2::certificate::mp3_certificate(
                &with_read_route(
                    reference_certificate(sys.mol(), &uhf, &scf_config, &basis_set.inner),
                    read_from,
                ),
                &auxbasis.inner.name,
                fc,
                &op,
            ),
        });
    }
    let rhf_config = rhf_config_conv(
        k_builder,
        budget,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    let df_guess = crate::scf::reference_plan("run_mp3", scf_df_guess, &rhf_config, sys.mol())?;
    let (rhf, read_from) = solve_rhf_reference(
        reference_file.as_ref(),
        "run_mp3",
        &sys,
        &rhf_config,
        &df_guess,
    )?;
    let mol = sys.mol();
    // The VVVV size guard inside mp3_energy used to resolve the budget itself
    // with a hardcoded `None` (env/auto-detect only), so a caller's budget
    // never reached it; it is now a parameter.
    let mp3 = mp3_energy_on(&dfbs, &rhf, frozen_core.unwrap_or(0), budget).map_err(make_err)?;
    Ok(PyMp3Result {
        e_hf: mp3.e_hf,
        e_mp2: mp3.e_mp2,
        e_mp3: mp3.e_mp3,
        e_corr: mp3.e_corr,
        e_total: mp3.e_total,
        certificate_data: ferric_core::certificate::with_anchor_envelope(
            ferric_mp2::certificate::mp3_certificate(
                &with_read_route(
                    reference_certificate(mol, &rhf, &rhf_config, &basis_set.inner),
                    read_from,
                ),
                &auxbasis.inner.name,
                frozen_core.unwrap_or(0),
                &op,
            ),
            "MP3",
            mol,
            &basis_set.inner,
            Some(&auxbasis.inner),
        ),
    })
}

// ── Laplace RI-MP2 ──

#[pyclass(frozen)]
#[pyo3(name = "LaplaceMp2Result")]
pub(crate) struct PyLaplaceMp2Result {
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    #[pyo3(get)]
    pub(crate) mp2_corr: f64,
    #[pyo3(get)]
    pub(crate) e_os: f64,
    #[pyo3(get)]
    pub(crate) e_ss: f64,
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
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

stored_method_result!(PyLaplaceMp2Result, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyLaplaceMp2Result {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    fn __repr__(&self) -> String {
        format!(
            "LaplaceMp2Result(total_energy={:.10}, mp2_corr={:.10})",
            self.total_energy, self.mp2_corr
        )
    }
    fn __str__(&self) -> String {
        format!(
            "Laplace RI-MP2 Total Energy: {:.10} Ha (corr: {:.10}, OS: {:.10}, SS: {:.10}) [SCF J/K: {}]",
            self.total_energy, self.mp2_corr, self.e_os, self.e_ss,
            self.jk_label,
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
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, n_quad=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_laplace_mp2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    n_quad: Option<usize>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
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
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyLaplaceMp2Result> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_laplace_mp2",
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
        "run_laplace_mp2",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let (rhf_config, jk) = mp2_reference_config(
        "run_laplace_mp2",
        &basis_set.inner.name,
        k_builder,
        memory_budget_gb,
        scf_jk,
        jk_auxbasis,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
        scf_ri_j_precision,
    )?;
    let op = Operator::coulomb();
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let df_guess =
        crate::scf::reference_plan("run_laplace_mp2", scf_df_guess, &rhf_config, sys.mol())?;
    let (rhf, read_from) = solve_rhf_reference(
        reference_file.as_ref(),
        "run_laplace_mp2",
        &sys,
        &rhf_config,
        &df_guess,
    )?;
    let mol = sys.mol();
    let r = laplace_ri_mp2_on(
        &dfbs,
        &rhf,
        n_quad.unwrap_or(ferric_mp2::laplace::DEFAULT_LAPLACE_POINTS),
        frozen_core.unwrap_or(0),
        budget,
    )
    .map_err(make_err)?;
    let certificate_data = ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::laplace_mp2_certificate(
            &with_read_route(
                reference_certificate(mol, &rhf, &rhf_config, &basis_set.inner),
                read_from,
            ),
            &auxbasis.inner.name,
            frozen_core.unwrap_or(0),
            &op,
            n_quad.unwrap_or(ferric_mp2::laplace::DEFAULT_LAPLACE_POINTS),
        ),
        "Laplace RI-MP2",
        mol,
        &basis_set.inner,
        Some(&auxbasis.inner),
    );
    Ok(PyLaplaceMp2Result {
        total_energy: r.total_energy,
        mp2_corr: r.mp2_corr,
        e_os: r.e_os,
        e_ss: r.e_ss,
        scf_jk: jk.mode.as_str().to_string(),
        jk_label: jk.label(rhf_config.k_builder),
        jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
        certificate_data,
    })
}

// ── Laplace SOS-MP2 ──

#[pyclass(frozen)]
#[pyo3(name = "SosMp2Result")]
pub(crate) struct PySosMp2Result {
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    /// The reference SCF: "RHF" for a singlet, "UHF" for multiplicity > 1
    /// (then `rhf_energy` is the UHF energy and `e_os` pairs the two spins).
    #[pyo3(get)]
    pub(crate) reference: String,
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    /// The SCALED correlation energy, `c_os * e_os`.
    #[pyo3(get)]
    pub(crate) sos_corr: f64,
    /// The UNSCALED opposite-spin correlation energy. Directly comparable
    /// against `run_rimp2(..)`'s opposite-spin component.
    #[pyo3(get)]
    pub(crate) e_os: f64,
    /// The `c_os` actually applied, echoed for provenance.
    #[pyo3(get)]
    pub(crate) c_os: f64,
    /// Quadrature points actually used.
    #[pyo3(get)]
    pub(crate) n_quad: usize,
    /// `"mo"` or `"ao"`, echoed so a caller can record which algebra ran.
    #[pyo3(get)]
    pub(crate) formulation: String,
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
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

stored_method_result!(PySosMp2Result, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PySosMp2Result {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    fn __repr__(&self) -> String {
        format!(
            "SosMp2Result(total_energy={:.10}, sos_corr={:.10}, formulation=\"{}\")",
            self.total_energy, self.sos_corr, self.formulation,
        )
    }
    fn __str__(&self) -> String {
        format!(
            "SOS-MP2 Total Energy: {:.10} Ha ({}: {:.10}, SOS corr: {:.10}, c_os={}, n_quad={}, formulation={}) [SCF J/K: {}]",
            self.total_energy, self.reference, self.rhf_energy, self.sos_corr, self.c_os, self.n_quad, self.formulation,
            self.jk_label,
        )
    }
}

/// Laplace-transform SOS-MP2: `E = c_os * E_OS`.
///
/// A molecule with multiplicity > 1 runs on a UHF reference (`result.reference`),
/// in the `"mo"` formulation only: `E_OS` then pairs an alpha with a beta
/// excitation and equals the `e_os` of `run_scs_mp2` to the quadrature error.
///
/// `formulation` selects the algebra:
///   - `"mo"` (default) — τ-weighted `(P|ia)` amplitudes.
///   - `"ao"` — occupied/virtual pseudo-densities. EXACT: same quantity as
///     `"mo"`, agreeing to round-off. Dense here, so not a scaling win.
///   - `"ao-sparse"` — Boys-localized, domain-restricted AO. The one
///     APPROXIMATE variant: it discards AO pairs outside every orbital domain,
///     converging to `"ao"` as `domain_cutoff_bohr` grows. Requires that
///     argument; passing it with `"mo"`/`"ao"` raises rather than being ignored.
///     The cutoff changes the energy only, not the cost.
///   - `"local"` — Boys LMOs x VV-HV localized virtuals; each LMO keeps the
///     virtuals within `domain_cutoff_bohr` (required). APPROXIMATE; the radius
///     sets the size of the dense Gram GEMM, so it changes cost and memory.
///
/// An unrecognized value raises rather than silently running the default.
///
/// There is deliberately no `c_ss`: SOS-MP2 *is* the `c_ss = 0` limit, which is
/// exactly what lets the Laplace denominator factorize. `c_os = 1.0` recovers
/// the bare opposite-spin MP2 energy (the tests' hard internal reference).
///
/// `memory_budget_gb` caps the resident 3-index tensors, same meaning as
/// elsewhere in this module. `"mo"` moves them to disk under a tight budget;
/// the AO path fails fast with a clear error rather than overshooting it.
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
#[pyo3(signature = (mol, basis_set, auxbasis=None, c_os=None, n_quad=None, frozen_core=None,
                    formulation=None, domain_cutoff_bohr=None, k_builder=None,
                    memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_laplace_sos_mp2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    c_os: Option<f64>,
    n_quad: Option<usize>,
    frozen_core: Option<FrozenCoreArg>,
    formulation: Option<&str>,
    domain_cutoff_bohr: Option<f64>,
    k_builder: Option<&str>,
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
    scf_ri_k_local: Option<f64>,
) -> PyResult<PySosMp2Result> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_laplace_sos_mp2",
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
        "run_laplace_sos_mp2",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let (rhf_config, jk) = mp2_reference_config(
        "run_laplace_sos_mp2",
        &basis_set.inner.name,
        k_builder,
        memory_budget_gb,
        scf_jk,
        jk_auxbasis,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
        scf_ri_j_precision,
    )?;
    let op = Operator::coulomb();
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let df_guess =
        crate::scf::reference_plan("run_laplace_sos_mp2", scf_df_guess, &rhf_config, sys.mol())?;
    let (rhf, read_from) = solve_reference(reference_file.as_ref(), &sys, &rhf_config, &df_guess)?;
    let mol = sys.mol();
    let form =
        SosFormulation::parse_config_str(formulation, domain_cutoff_bohr).map_err(make_err)?;
    let cfg = SosMp2Config {
        c_os: c_os.unwrap_or(ferric_mp2::laplace::DEFAULT_SOS_C_OS),
        frozen_core: frozen_core.unwrap_or(0),
        n_quad: n_quad.unwrap_or(ferric_mp2::laplace::DEFAULT_LAPLACE_POINTS),
        memory_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        domain_cutoff_bohr,
    };
    let r = laplace_sos_mp2_on(&dfbs, &rhf, &cfg, form).map_err(make_err)?;
    let certificate_data = ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::sos_mp2_certificate(
            &with_read_route(
                reference_certificate(mol, &rhf, &rhf_config, &basis_set.inner),
                read_from,
            ),
            &auxbasis.inner.name,
            &cfg,
            form,
            &op,
        ),
        "Laplace SOS-MP2",
        mol,
        &basis_set.inner,
        Some(&auxbasis.inner),
    );
    Ok(PySosMp2Result {
        total_energy: r.total_energy,
        reference: reference_name(&rhf),
        rhf_energy: rhf.energy,
        sos_corr: r.sos_corr,
        e_os: r.e_os,
        c_os: r.c_os,
        n_quad: r.n_quad,
        formulation: match form {
            SosFormulation::Mo => "mo".to_string(),
            SosFormulation::Ao => "ao".to_string(),
            SosFormulation::AoSparse(_) => "ao-sparse".to_string(),
            SosFormulation::Local(_) => "local".to_string(),
        },
        scf_jk: jk.mode.as_str().to_string(),
        jk_label: jk.label(rhf_config.k_builder),
        jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
        certificate_data,
    })
}

// ── Attenuated RI-MP2 ──

#[pyclass(frozen)]
#[pyo3(name = "AttenuatedMp2Result")]
pub(crate) struct PyAttenuatedMp2Result {
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    /// The reference SCF: "RHF" for a singlet, "UHF" for multiplicity > 1
    /// (then `rhf_energy` is the UHF energy, `e_os = E_ab` and
    /// `e_ss = E_aa + E_bb`).
    #[pyo3(get)]
    pub(crate) reference: String,
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    #[pyo3(get)]
    pub(crate) mp2_corr: f64,
    #[pyo3(get)]
    pub(crate) e_os: f64,
    #[pyo3(get)]
    pub(crate) e_ss: f64,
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
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

stored_method_result!(PyAttenuatedMp2Result, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyAttenuatedMp2Result {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    fn __repr__(&self) -> String {
        format!(
            "AttenuatedMp2Result(total_energy={:.10}, mp2_corr={:.10})",
            self.total_energy, self.mp2_corr
        )
    }
    fn __str__(&self) -> String {
        format!(
            "Attenuated RI-MP2 Total Energy: {:.10} Ha (RHF: {:.10}, corr: {:.10}, OS: {:.10}, SS: {:.10}) [SCF J/K: {}]",
            self.total_energy, self.rhf_energy, self.mp2_corr, self.e_os, self.e_ss,
            self.jk_label,
        )
    }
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
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, omega=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_attenuated_rimp2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    omega: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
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
    scf_ri_k_local: Option<f64>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyAttenuatedMp2Result> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_attenuated_rimp2",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_attenuated_rimp2",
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
        "run_attenuated_rimp2",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let (rhf_config, jk) = mp2_reference_config(
        "run_attenuated_rimp2",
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
    let df_guess =
        crate::scf::reference_plan("run_attenuated_rimp2", scf_df_guess, &rhf_config, sys.mol())?;
    let (rhf, read_from) = solve_reference(reference_file.as_ref(), &sys, &rhf_config, &df_guess)?;
    let mol = sys.mol();
    // omega is supplied in Å⁻¹; convert to Bohr⁻¹ for the operator.
    let cfg = AttenuatedMp2Config {
        omega: omega.unwrap_or(ferric_mp2::attenuated::DEFAULT_OMEGA_PER_ANGSTROM)
            * ferric_core::units::BOHR_INV_PER_ANG_INV,
        scaling: 1.0,
        frozen_core: frozen_core.unwrap_or(0),
        screen_thresh: None,
        memory_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
    };
    if omega.is_none() {
        warn_outside_fit(
            py,
            ferric_mp2::parameter_fit::ATT_MP2_ERFC,
            &basis_set.inner.name,
            cfg.frozen_core,
            mol,
        );
    }
    let r = attenuated_ri_mp2_on(&dfbs, &rhf, &cfg).map_err(make_err)?;
    let certificate_data = ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::att_rimp2_certificate(
            &with_read_route(
                reference_certificate(mol, &rhf, &rhf_config, &basis_set.inner),
                read_from,
            ),
            &auxbasis.inner.name,
            &cfg,
        ),
        "Attenuated RI-MP2",
        mol,
        &basis_set.inner,
        Some(&auxbasis.inner),
    );
    Ok(PyAttenuatedMp2Result {
        total_energy: r.total_energy,
        reference: reference_name(&rhf),
        rhf_energy: rhf.energy,
        mp2_corr: r.mp2_corr,
        e_os: r.spin_components.e_os,
        e_ss: r.spin_components.e_ss,
        scf_jk: jk.mode.as_str().to_string(),
        jk_label: jk.label(rhf_config.k_builder),
        jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
        certificate_data,
    })
}

/// Warn when a run uses `fit`'s parameters outside the setting they were
/// fitted in ([`ferric_mp2::parameter_fit`], the CLI's notices).
pub(crate) fn warn_outside_fit(
    py: Python<'_>,
    fit: ferric_mp2::parameter_fit::ParameterFit,
    basis_name: &str,
    frozen_core: usize,
    mol: &Molecule,
) {
    for line in fit.notices(Some(basis_name), frozen_core, mol.auto_frozen_core()) {
        crate::scf::emit_runtime_warning(py, line);
    }
}

// ── terfc-attenuated RI-MP2 (exact terfc via interpolation tables) ──

/// MP2(terfc): RI-MP2 with the EXACT tempered-erfc operator (Dutoi/Goldey
/// interpolation tables), a single cutoff `r0` (Å). SCF stays full-Coulomb; only
/// the MP2 correlation is attenuated. Requires the terfc tables on disk
/// (`pip install "ferric[terf]"`). `r0` omitted: the basis-aware default of
/// `ferric_mp2::terfc_r0` (S66-trained, no counterpoise; 1.35 Å for
/// aug-cc-pVTZ, 1.05 Å for aug-cc-pVDZ); an untabulated basis raises
/// ValueError. An explicit `r0` always wins.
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
#[pyo3(signature = (mol, basis_set, auxbasis=None, r0=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_terfc_rimp2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    r0: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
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
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyRiMp2Result> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_terfc_rimp2",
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
        "run_terfc_rimp2",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let (rhf_config, jk) = mp2_reference_config(
        "run_terfc_rimp2",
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
    let df_guess =
        crate::scf::reference_plan("run_terfc_rimp2", scf_df_guess, &rhf_config, sys.mol())?;
    let (rhf, read_from) = solve_reference(reference_file.as_ref(), &sys, &rhf_config, &df_guess)?;
    let mol = sys.mol();
    // r0 supplied in Å; convert to Bohr for the operator.
    let resolved = ferric_mp2::terfc_r0::resolve_terfc_r0(&basis_set.inner.name, r0)
        .map_err(crate::errors::input_err)?;
    if let Some(note) = &resolved.note {
        println!("{note}");
    }
    let r0_bohr = resolved.r0_angstrom * ANGSTROM_TO_BOHR;
    let terfc_op = Operator::terfc(r0_bohr);
    if r0.is_none() {
        warn_outside_fit(
            py,
            ferric_mp2::parameter_fit::ATT_MP2_TERFC,
            &basis_set.inner.name,
            frozen_core.unwrap_or(0),
            mol,
        );
    }
    let mp2_config = RiMp2Config {
        frozen_core: frozen_core.unwrap_or(0),
        memory_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
        ..Default::default()
    };
    // Open shell: the unrestricted RI-MP2 under the same terfc operator.
    let mp2 = if rhf.spin == ferric_scf::Spin::Unrestricted {
        let u = ferric_mp2::u_rimp2::u_ri_mp2_with_op_on(&dfbs, terfc_op, &rhf, &mp2_config)
            .map_err(make_err)?;
        ferric_mp2::rimp2::RiMp2Result {
            mp2_corr: u.mp2_corr,
            total_energy: u.total_energy,
            precision: u.precision,
        }
    } else {
        ri_mp2_with_op_on(&dfbs, terfc_op, &rhf, &mp2_config).map_err(make_err)?
    };
    let certificate_data = ferric_scf::certificate::ri_correlation_certificate(
        "att-rimp2",
        &with_read_route(
            reference_certificate(mol, &rhf, &rhf_config, &basis_set.inner),
            read_from,
        ),
        &auxbasis.inner.name,
        frozen_core.unwrap_or(0),
        &terfc_op,
    )
    .with_precision(&mp2.precision);
    Ok(PyRiMp2Result {
        total_energy: mp2.total_energy,
        rhf_energy: rhf.energy,
        mp2_corr: mp2.mp2_corr,
        // The reference above is RHF or UHF.
        e_singles: None,
        reference: reference_name(&rhf),
        local: None,
        scf_jk: jk.mode.as_str().to_string(),
        jk_label: jk.label(rhf_config.k_builder),
        jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
        precision_rec: mp2.precision,
        scf_precision_rec: rhf.precision.clone(),
        certificate_data,
        gradient_data: None,
        f12_correction: None,
        f12_doubles: None,
        f12_singles: None,
        f12_coupling: None,
        f12_gamma: None,
    })
}

// ── SCS-MP2 ──

#[pyclass(frozen)]
#[pyo3(name = "ScsMp2Result")]
pub(crate) struct PyScsMp2Result {
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    /// The reference SCF: "RHF" for a singlet, "UHF" for multiplicity > 1
    /// (then `rhf_energy` is the UHF energy, `e_os = E_ab` and
    /// `e_ss = E_aa + E_bb`).
    #[pyo3(get)]
    pub(crate) reference: String,
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    #[pyo3(get)]
    pub(crate) scs_corr: f64,
    #[pyo3(get)]
    pub(crate) e_os: f64,
    #[pyo3(get)]
    pub(crate) e_ss: f64,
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
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

impl PyScsMp2Result {
    /// The result of `run_scs_mp2` / `run_scs_mp2_2terfc`.
    fn new(
        r: &ferric_mp2::scs::ScsMp2Result,
        rhf: &ferric_scf::result::ScfResult,
        (jk, k_builder): (
            ferric_scf::scf_jk::ScfJk,
            Option<ferric_scf::options::KBuilderKind>,
        ),
        certificate_data: ferric_core::certificate::Certificate,
    ) -> Self {
        Self {
            total_energy: r.total_energy,
            reference: reference_name(rhf),
            rhf_energy: rhf.energy,
            scs_corr: r.scs_corr,
            e_os: r.e_os,
            e_ss: r.e_ss,
            scf_jk: jk.mode.as_str().to_string(),
            jk_label: jk.label(k_builder),
            jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
            certificate_data,
        }
    }
}

stored_method_result!(PyScsMp2Result, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyScsMp2Result {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    fn __repr__(&self) -> String {
        format!(
            "ScsMp2Result(total_energy={:.10}, scs_corr={:.10})",
            self.total_energy, self.scs_corr
        )
    }
    fn __str__(&self) -> String {
        format!(
            "SCS-MP2 Total Energy: {:.10} Ha (RHF: {:.10}, SCS corr: {:.10}, OS: {:.10}, SS: {:.10}) [SCF J/K: {}]",
            self.total_energy, self.rhf_energy, self.scs_corr, self.e_os, self.e_ss,
            self.jk_label,
        )
    }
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
/// `relativistic="x2c1e"` (default None, nonrelativistic): the reference SCF
/// uses the spin-free X2C-1e core Hamiltonian, as in `run_rhf`, and the
/// correlation energy is evaluated on its orbitals (the CLI's
/// `[scf] relativistic` for this kind). Energies only; an ECP atom raises.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, auxbasis=None, c_os=None, c_ss=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, relativistic=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_scs_mp2(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    c_os: Option<f64>,
    c_ss: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_jk: Option<&str>,
    jk_auxbasis: Option<&str>,
    scf_ri_j_precision: Option<&str>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    relativistic: Option<&str>,
    scf_df_guess: Option<bool>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyScsMp2Result> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_scs_mp2",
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
        "run_scs_mp2",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let (mut rhf_config, jk) = mp2_reference_config(
        "run_scs_mp2",
        &basis_set.inner.name,
        k_builder,
        memory_budget_gb,
        scf_jk,
        jk_auxbasis,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
        scf_ri_j_precision,
    )?;
    rhf_config.relativistic = crate::scf::parse_relativistic(relativistic)?;
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let df_guess = crate::scf::reference_plan("run_scs_mp2", scf_df_guess, &rhf_config, sys.mol())?;
    let (rhf, read_from) = solve_reference(reference_file.as_ref(), &sys, &rhf_config, &df_guess)?;
    let mol = sys.mol();
    let d = ScsMp2Config::default();
    let cfg = ScsMp2Config {
        c_os: c_os.unwrap_or(d.c_os),
        c_ss: c_ss.unwrap_or(d.c_ss),
        frozen_core: frozen_core.unwrap_or(0),
        memory_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
    };
    let r = scs_mp2_on(&dfbs, &rhf, &cfg).map_err(make_err)?;
    let certificate_data = ferric_core::certificate::with_anchor_envelope(
        ferric_mp2::certificate::scs_mp2_certificate(
            &with_read_route(
                reference_certificate(mol, &rhf, &rhf_config, &basis_set.inner),
                read_from,
            ),
            &auxbasis.inner.name,
            &cfg,
        ),
        "SCS-MP2",
        mol,
        &basis_set.inner,
        Some(&auxbasis.inner),
    );
    Ok(PyScsMp2Result::new(
        &r,
        &rhf,
        (jk, rhf_config.k_builder),
        certificate_data,
    ))
}

/// SCS-MP2(2terfc): dual-attenuated SCS-MP2 (Goldey & Head-Gordon, J. Phys.
/// Chem. B 118, 6519 (2014)) using the EXACT terfc operator at two cutoffs `r0_bonded` < `r0_nonbonded`
/// (Å). E = c_OS·E_OS(r0_1) + c_SS·[E_SS(r0_2) − E_SS(r0_1)]. Requires the terfc
/// tables (`pip install "ferric[terf]"`). The parameters are the aug-cc-pVTZ fit (r0=0.75/1.05 Å, c_OS=1.27, c_SS=4.05); other bases need explicit r0_bonded and r0_nonbonded (ValueError otherwise).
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
#[pyo3(signature = (mol, basis_set, auxbasis=None, r0_bonded=None, r0_nonbonded=None, c_os=None, c_ss=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_scs_mp2_2terfc(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    r0_bonded: Option<f64>,
    r0_nonbonded: Option<f64>,
    c_os: Option<f64>,
    c_ss: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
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
    scf_ri_k_local: Option<f64>,
) -> PyResult<PyScsMp2Result> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_scs_mp2_2terfc",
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
        "run_scs_mp2_2terfc",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let (rhf_config, jk) = mp2_reference_config(
        "run_scs_mp2_2terfc",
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
    let df_guess =
        crate::scf::reference_plan("run_scs_mp2_2terfc", scf_df_guess, &rhf_config, sys.mol())?;
    let (rhf, read_from) = solve_reference(reference_file.as_ref(), &sys, &rhf_config, &df_guess)?;
    let mol = sys.mol();
    const ANG2BOHR: f64 = ANGSTROM_TO_BOHR;
    let params = ferric_mp2::terfc_r0::resolve_scs_2terfc(
        &basis_set.inner.name,
        r0_bonded,
        r0_nonbonded,
        c_os,
        c_ss,
    )
    .map_err(crate::errors::input_err)?;
    if let Some(note) = &params.note {
        println!("{note}");
    }
    let cfg = ScsMp2TerfcConfig {
        r0_bonded: params.r0_bonded_angstrom * ANG2BOHR,
        r0_nonbonded: params.r0_nonbonded_angstrom * ANG2BOHR,
        c_os: params.c_os,
        c_ss: params.c_ss,
        frozen_core: frozen_core.unwrap_or(0),
        memory_budget_bytes: budget_bytes_from_gb(memory_budget_gb),
    };
    if cfg.r0_nonbonded <= cfg.r0_bonded {
        return Err(crate::errors::input_err("r0_nonbonded must be > r0_bonded"));
    }
    if [r0_bonded, r0_nonbonded, c_os, c_ss]
        .iter()
        .any(Option::is_none)
    {
        warn_outside_fit(
            py,
            ferric_mp2::parameter_fit::SCS_MP2_2TERFC,
            &basis_set.inner.name,
            cfg.frozen_core,
            mol,
        );
    }
    let r = scs_mp2_2terfc_on(&dfbs, &rhf, &cfg).map_err(make_err)?;
    let certificate_data = ferric_mp2::certificate::scs_mp2_2terfc_certificate(
        &with_read_route(
            reference_certificate(mol, &rhf, &rhf_config, &basis_set.inner),
            read_from,
        ),
        &auxbasis.inner.name,
        &cfg,
    );
    Ok(PyScsMp2Result::new(
        &r,
        &rhf,
        (jk, rhf_config.k_builder),
        certificate_data,
    ))
}

// ── MP2-V (attenuated MP2 + Eq.-11-damped VV10, JCTC 11, 4159 (2015)) ──

#[pyclass(frozen)]
#[pyo3(name = "Mp2VResult")]
pub(crate) struct PyMp2VResult {
    /// E_HF + E_c^attMP2 + E_nl^VV10.
    #[pyo3(get)]
    pub(crate) total_energy: f64,
    #[pyo3(get)]
    pub(crate) rhf_energy: f64,
    /// The SCF reference: "RHF", or "UHF" for an open-shell molecule
    /// (`rhf_energy` is then the UHF energy, `e_os` = E_ab and
    /// `e_ss` = E_aa + E_bb).
    #[pyo3(get)]
    pub(crate) reference: String,
    /// Attenuated MP2 correlation energy (terfc/erfc at r0, optionally
    /// decoupled omega).
    #[pyo3(get)]
    pub(crate) att_mp2_corr: f64,
    /// VV10 nonlocal correlation, damped per `vv10_damping` (Eq. 11 by
    /// default). NOTE: the damping makes this LESS negative, not more — the
    /// dispersion it supplies is a difference effect (dimer minus monomers).
    #[pyo3(get)]
    pub(crate) vv10_e_nl: f64,
    #[pyo3(get)]
    pub(crate) e_os: f64,
    #[pyo3(get)]
    pub(crate) e_ss: f64,
    /// Grid points in the VV10 nonlocal integration (tells a suspiciously
    /// small E_nl from a suspiciously small grid).
    #[pyo3(get)]
    pub(crate) n_nlc_points: usize,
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
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

stored_method_result!(PyMp2VResult, total_energy: total_energy, certificate: certificate_data);

#[pymethods]
impl PyMp2VResult {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::method_result::certificate_getter(py, self)
    }
    fn __repr__(&self) -> String {
        format!(
            "Mp2VResult(total_energy={:.10}, att_mp2_corr={:.10}, vv10_e_nl={:.10})",
            self.total_energy, self.att_mp2_corr, self.vv10_e_nl,
        )
    }
    fn __str__(&self) -> String {
        format!(
            "MP2-V Total Energy: {:.10} Ha ({}: {:.10}, att-MP2 corr: {:.10}, VV10 E_nl: {:.10}) [SCF J/K: {}]",
            self.total_energy, self.reference, self.rhf_energy, self.att_mp2_corr, self.vv10_e_nl,
            self.jk_label,
        )
    }
}

/// MP2-V (Goldey/Belzunces/Head-Gordon, JCTC 11, 4159 (2015)):
/// E = E_HF + E_c^attMP2(r0[, omega]) + E_nl^VV10 damped by 1 − terfc(R; r0[, omega])².
///
/// An RHF reference, or for an open-shell molecule the UHF one with the
/// unrestricted attenuated MP2, which warns: (r0, b, C) were fitted on
/// closed-shell dimers only. Units at this boundary: `r0` in Å (default 1.00, the published
/// value), `omega` in Å⁻¹ (default None = the Dutoi curvature link
/// ω = 1/(r0√2), the published method; setting it decouples the terfc seam
/// sharpness and reaches BOTH halves of Eq. 11 in lockstep — unparameterized
/// until b is refit). `attenuator`: "terfc" (published; needs
/// the terf tables, `pip install "ferric[terf]"`) or "erfc" (table-free control; rejects `omega`).
/// `vv10_damping`: "terfc" (published Eq. 11) or "none" (bare VV10 —
/// double-counts short range, measurement-only). b defaults 11.0, c 0.0089.
///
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
#[pyo3(signature = (mol, basis_set, auxbasis=None, r0=None, b=None, c=None, omega=None, attenuator=None, vv10_damping=None, frozen_core=None, k_builder=None, memory_budget_gb=None, scf_jk=None, jk_auxbasis=None, scf_ri_j_precision=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false, scf_ri_k_local=None, omega_ang=None, omega_bohr=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mp2_v(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    r0: Option<f64>,
    b: Option<f64>,
    c: Option<f64>,
    omega: Option<f64>,
    attenuator: Option<&str>,
    vv10_damping: Option<&str>,
    frozen_core: Option<FrozenCoreArg>,
    k_builder: Option<&str>,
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
    scf_ri_k_local: Option<f64>,
    omega_ang: Option<f64>,
    omega_bohr: Option<f64>,
) -> PyResult<PyMp2VResult> {
    let omega = crate::omega_unit::resolve(
        py,
        "run_mp2_v",
        crate::omega_unit::OmegaUnit::AngstromInverse,
        omega,
        omega_ang,
        omega_bohr,
    )?;
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_mp2_v",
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
        "run_mp2_v",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let (rhf_config, jk) = mp2_reference_config(
        "run_mp2_v",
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
    let df_guess = crate::scf::reference_plan("run_mp2_v", scf_df_guess, &rhf_config, sys.mol())?;
    let (rhf, read_from) = solve_reference(reference_file.as_ref(), &sys, &rhf_config, &df_guess)?;
    let mol = sys.mol();

    // Start from the published MP2-V(terfc, aTZ) parameterization and override
    // only what the caller set (same construction order as the CLI's
    // build_att_vv10_config: damping BEFORE r0, so from_r0_angstrom sees the
    // final damping variant and keeps Eq. 11's two halves in lockstep).
    let mut cfg = AttVv10Config::mp2_v_terfc_atz();
    cfg.attenuator = match attenuator.unwrap_or("terfc") {
        "terfc" => AttVv10Attenuator::Terfc,
        "erfc" => AttVv10Attenuator::Erfc,
        other => {
            return Err(crate::errors::input_err(format!(
            "unknown attenuator \"{other}\"; expected \"terfc\" (published) or \"erfc\" (control)"
        )))
        }
    };
    cfg.vv10_damping = match vv10_damping.unwrap_or("terfc") {
        "terfc" => ferric_dft::vv10::Vv10Damping::Terfc {
            r0_bohr: cfg.r0_bohr,
            // Seam sharpness derives from `cfg.omega` at evaluation time
            // (effective_vv10_damping) — never duplicated here.
            omega_bohr_inv: None,
        },
        "none" => ferric_dft::vv10::Vv10Damping::None,
        other => return Err(crate::errors::input_err(format!(
            "unknown vv10_damping \"{other}\"; expected \"terfc\" (published, Eq. 11) or \"none\" (bare VV10, double-counts short range)"
        ))),
    };
    if let Some(r0_ang) = r0 {
        if !r0_ang.is_finite() || r0_ang <= 0.0 {
            return Err(crate::errors::input_err(format!(
                "r0 must be finite and > 0 (got {r0_ang} A)"
            )));
        }
        cfg = cfg.from_r0_angstrom(r0_ang);
    }
    if let Some(b) = b {
        cfg.vv10.b = b;
    }
    if let Some(c) = c {
        cfg.vv10.c = c;
    }
    // omega is supplied in Å⁻¹ (same boundary convention as run_rs_mp2_rpa's
    // terf_omega); Bohr⁻¹ internally. Validation (finite/positive, terfc-only)
    // is the library's, so the error text cannot drift from the CLI's.
    cfg.omega = omega.map(|w| w * ferric_core::units::BOHR_INV_PER_ANG_INV);
    cfg.frozen_core = frozen_core.unwrap_or(0);
    cfg.memory_budget_bytes = budget_bytes_from_gb(memory_budget_gb);

    warn_outside_fit(
        py,
        ferric_mp2::parameter_fit::MP2_V,
        &basis_set.inner.name,
        cfg.frozen_core,
        mol,
    );
    let r = if rhf.spin == ferric_scf::Spin::Unrestricted {
        ferric_mp2::att_vv10::u_att_mp2_vv10_on(&dfbs, &rhf, &cfg)
    } else {
        att_mp2_vv10_on(&dfbs, &rhf, &cfg)
    }
    .map_err(make_err)?;
    if r.is_open_shell_extrapolation() {
        crate::scf::emit_runtime_warning(
            py,
            ferric_mp2::parameter_fit::MP2_V_OPEN_SHELL.to_string(),
        );
    }
    let (e_os, e_ss) = match &r.spin_components {
        AttVv10SpinComponents::Restricted(s) => (s.e_os, s.e_ss),
        AttVv10SpinComponents::Unrestricted(u) => (u.e_ab, u.e_aa + u.e_bb),
    };
    let certificate_data = ferric_mp2::certificate::mp2_v_certificate(
        &with_read_route(
            reference_certificate(mol, &rhf, &rhf_config, &basis_set.inner),
            read_from,
        ),
        &auxbasis.inner.name,
        &cfg,
    );
    Ok(PyMp2VResult {
        total_energy: r.total,
        rhf_energy: r.e_hf,
        reference: reference_name(&rhf),
        att_mp2_corr: r.e_c_att_mp2,
        vv10_e_nl: r.e_nl_vv10,
        e_os,
        e_ss,
        n_nlc_points: r.n_nlc_points,
        scf_jk: jk.mode.as_str().to_string(),
        jk_label: jk.label(rhf_config.k_builder),
        jk_auxbasis: jk.aux.as_ref().map(|a| a.label().to_string()),
        certificate_data,
    })
}

/// MP2-V scan on ONE converged RHF reference: the attenuated-MP2 half for
/// every `(r0, omega)` arm and the damped VV10 half for every arm x `b`.
///
/// `arms` is a list of `(r0_angstrom, omega_inverse_angstrom_or_None)`; `None`
/// is the published linked width. `bs` is the list of VV10 `b` values. SCF is
/// run once. Returns a dict with `rhf_energy`, `n_nlc_points`, and `arms`: a
/// list (same order) of dicts `{r0, omega, att_mp2_corr, e_os, e_ss,
/// vv10_e_nl: [per b]}`. `total(arm, k) = rhf_energy + att_mp2_corr +
/// vv10_e_nl[k]`. Same units/semantics as `run_mp2_v`; closed shell, terfc
/// only. `nlc_grid=(n_radial, n_angular)` (default (50, 50), the ferric NLC
/// default). `df_j_aux`/`df_k_aux` name JK-fit sets for RI-J / RI-K; unset is
/// exact four-centre J/K. `include_coulomb_mp2=True`
/// adds `mp2_coulomb_corr` (plain RI-MP2 correlation, same SCF/aux/frozen core).
///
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
#[pyo3(signature = (mol, basis_set, auxbasis, arms, bs, c=None, frozen_core=None, nlc_grid=None, df_j_aux=None, df_k_aux=None, k_builder=None, memory_budget_gb=None, include_coulomb_mp2=false, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_ri_j_precision=None, scf_df_guess=None, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mp2_v_scan(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    arms: Vec<(f64, Option<f64>)>,
    bs: Vec<f64>,
    c: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    nlc_grid: Option<(usize, usize)>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    include_coulomb_mp2: bool,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_ri_j_precision: Option<&str>,
    scf_df_guess: Option<bool>,
    scf_ri_k_local: Option<f64>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_mp2_v_scan",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    use pyo3::types::{PyDict, PyList};
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    for (r0, _) in &arms {
        if !r0.is_finite() || *r0 <= 0.0 {
            return Err(crate::errors::input_err(format!(
                "r0 must be finite and > 0 (got {r0} A)"
            )));
        }
    }
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let mol = sys.mol();
    let ri_j_precision = parse_ri_j_precision(scf_ri_j_precision)?;
    let mut rcfg = rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    rcfg.ri_j_precision = ri_j_precision;
    let rcfg = crate::DfAuxKwargs::new(df_j_aux, df_k_aux).apply(rcfg)?;
    let df_guess = crate::scf::reference_plan("run_mp2_v_scan", scf_df_guess, &rcfg, sys.mol())?;
    let rhf = sys
        .solve_rhf_reference(&rcfg, &df_guess)
        .and_then(ScfResult::into_converged)
        .map_err(make_err)?;
    let mut base = AttVv10Config::mp2_v_terfc_atz();
    if let Some(c) = c {
        base.vv10.c = c;
    }
    base.frozen_core = frozen_core.unwrap_or(0);
    base.memory_budget_bytes = budget_bytes_from_gb(memory_budget_gb);
    if let Some((nr, na)) = nlc_grid {
        base.nlc_grid.n_radial = nr;
        base.nlc_grid.n_angular = na;
    }
    let scan_arms: Vec<AttVv10ScanArm> = arms
        .iter()
        .map(|(r0, w)| AttVv10ScanArm {
            r0_bohr: r0 * ferric_core::units::BOHR_PER_ANG,
            omega: w.map(|w| w * ferric_core::units::BOHR_INV_PER_ANG_INV),
        })
        .collect();
    let r = att_mp2_vv10_scan_on(&dfbs, &rhf, &base, &scan_arms, &bs, include_coulomb_mp2)
        .map_err(make_err)?;
    let out = PyDict::new(py);
    out.set_item("rhf_energy", r.e_hf)?;
    out.set_item("n_nlc_points", r.n_nlc_points)?;
    out.set_item("mp2_coulomb_corr", r.e_c_mp2_coulomb)?;
    let lst = PyList::empty(py);
    let scf_certificate = reference_certificate(mol, &rhf, &rcfg, &basis_set.inner);
    for ((arm, res), scan_arm) in arms.iter().zip(r.arms.iter()).zip(&scan_arms) {
        let d = PyDict::new(py);
        // The config this arm ran with, as `att_mp2_vv10_scan` builds it; the
        // same builder as `run_mp2_v`. The scanned `b` values change only the
        // VV10 energies of the arm, so one certificate covers its `b` list.
        let mut arm_cfg = base.clone();
        arm_cfg.r0_bohr = scan_arm.r0_bohr;
        arm_cfg.omega = scan_arm.omega;
        arm_cfg.vv10_damping = ferric_dft::vv10::Vv10Damping::Terfc {
            r0_bohr: scan_arm.r0_bohr,
            omega_bohr_inv: None,
        };
        let certificate = ferric_mp2::certificate::mp2_v_certificate(
            &scf_certificate,
            &auxbasis.inner.name,
            &arm_cfg,
        )
        .with_approximation("vv10-b-scan", format!("b in {bs:?}, c = {}", base.vv10.c));
        d.set_item("certificate", certificate_dict(py, &certificate)?)?;
        d.set_item("r0", arm.0)?;
        d.set_item("omega", arm.1)?;
        d.set_item("att_mp2_corr", res.e_c_att_mp2)?;
        d.set_item("e_os", res.e_os)?;
        d.set_item("e_ss", res.e_ss)?;
        d.set_item("vv10_e_nl", res.e_nl_vv10.clone())?;
        lst.append(d)?;
    }
    out.set_item("arms", lst)?;
    Ok(out.unbind())
}

/// RESEARCH: VV10 E_nl on the plain-HF density of `mol` for alternative pair-kernel
/// weights (benchmarks/a24-mp2v-refit Addendum A). `specs` = list of
/// `(kind, r0_angstrom, r0_times_omega_or_None, power)` with kind "none" (bare VV10),
/// "eq11" (1 - terfc^2, the production Eq. 11 factor) or "terf" (terf^power,
/// terf = 1 - terfc). `r0_times_omega=None` is the linked width. Returns one E_nl
/// (Ha) per spec. Closed shell, post-HF; no MP2 is run.
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` solves. `memory_budget_gb` (GiB) bounds the reference SCF as in `run_rhf`.
#[pyfunction]
#[pyo3(signature = (mol, basis_set, specs, b=11.0, c=0.0089, nlc_grid=None, df_j_aux=None, df_k_aux=None, scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_ri_j_precision=None, scf_df_guess=None, memory_budget_gb=None, scf_ri_k_local=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_vv10_variants(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    specs: Vec<(String, f64, Option<f64>, i32)>,
    b: f64,
    c: f64,
    nlc_grid: Option<(usize, usize)>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_ri_j_precision: Option<&str>,
    scf_df_guess: Option<bool>,
    memory_budget_gb: Option<f64>,
    scf_ri_k_local: Option<f64>,
) -> PyResult<Vec<f64>> {
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    use ferric_dft::vv10::{Vv10Damping, Vv10Weight};
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let sys = prepare(py, mol, basis_set)?;
    let mol = sys.mol();
    let mut rcfg = rhf_config_conv(
        None,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    rcfg.ri_j_precision = parse_ri_j_precision(scf_ri_j_precision)?;
    let rcfg = crate::DfAuxKwargs::new(df_j_aux, df_k_aux).apply(rcfg)?;
    let df_guess = crate::scf::reference_plan("run_vv10_variants", scf_df_guess, &rcfg, sys.mol())?;
    let rhf = sys
        .solve_rhf_reference(&rcfg, &df_guess)
        .and_then(ScfResult::into_converged)
        .map_err(make_err)?;
    let mut weights = Vec::new();
    for (kind, r0, rw, power) in &specs {
        let r0_bohr = r0 * ferric_core::units::BOHR_PER_ANG;
        let omega = rw.map(|x| x / r0_bohr);
        weights.push(match kind.as_str() {
            "none" => Vv10Weight::Damping(Vv10Damping::None),
            "eq11" => Vv10Weight::Damping(Vv10Damping::Terfc {
                r0_bohr,
                omega_bohr_inv: omega,
            }),
            "terf" => Vv10Weight::TerfPower {
                r0_bohr,
                omega_bohr_inv: omega,
                power: *power,
            },
            other => {
                return Err(crate::errors::input_err(format!(
                    "unknown kind \"{other}\"; expected none|eq11|terf"
                )))
            }
        });
    }
    let mut grid = ferric_dft::grid::AtomicGridConfig {
        n_radial: 50,
        n_angular: 50,
        prune: None,
        weight_cut: None,
        partition: ferric_dft::becke::PartitionScheme::Becke,
    };
    if let Some((nr, na)) = nlc_grid {
        grid.n_radial = nr;
        grid.n_angular = na;
    }
    ferric_mp2::att_vv10::vv10_weighted_energies_on_density(
        mol,
        &basis_set.inner,
        rhf.density_total(),
        &ferric_dft::libxc::Vv10Params { c, b },
        &weights,
        &grid,
    )
    .map_err(make_err)
}
