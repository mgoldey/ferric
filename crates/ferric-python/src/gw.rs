//! GW and BSE bindings: moved verbatim from `lib.rs`.

use super::*;
use crate::frozen_core::FrozenCoreArg;
use crate::reference_file::{
    solve_ks_ladder_reference, solve_open_shell_reference, solve_rhf_reference, with_read_route,
    ReferenceFile,
};

// ── GW (closed-shell: G0W0 / COHSEX / evGW0 / evGW) ──
//
// `run_u_gw` is wired below; `bse.rs`'s `run_bse_tda` is wired further down
// (see `run_cis_tda`/`run_bse_c6`/`run_bse_c6_ks`'s note there).

#[pyclass(frozen)]
#[pyo3(name = "GwResult")]
pub(crate) struct PyGwResult {
    #[pyo3(get)]
    pub(crate) ref_energy: f64,
    /// MO indices (absolute) for which QP energies were computed.
    #[pyo3(get)]
    pub(crate) mo_indices: Vec<usize>,
    /// Mean-field (input) orbital energies for those MOs, Ha.
    pub(crate) eps_mf: Vec<f64>,
    /// QP energies (final), Ha.
    pub(crate) eps_qp: Vec<f64>,
    /// Exchange self-energy Σ_x (diagonal MO), Ha.
    pub(crate) sigma_x: Vec<f64>,
    /// Correlation self-energy Σ_c at the converged QP energy, Ha.
    pub(crate) sigma_c: Vec<f64>,
    /// Z-factor (renormalization), dimensionless.
    pub(crate) z_factor: Vec<f64>,
    /// Per-state QP Newton-solve convergence flag, aligned with `mo_indices`.
    /// `false` ⇒ that MO's `eps_qp`/`sigma_c`/`z_factor` is the Newton
    /// solver's last iterate, not a converged root. Always all-`true` for
    /// COHSEX (closed-form).
    #[pyo3(get)]
    pub(crate) qp_converged: Vec<bool>,
    /// evGW/evGW0 outer eigenvalue self-consistency iteration count (0 for
    /// G0W0/COHSEX).
    #[pyo3(get)]
    pub(crate) n_ev_iter: usize,
    /// Whether the evGW/evGW0 outer loop met `ev_conv_thresh` within
    /// `max_ev_iter`. Always `true` for G0W0/COHSEX.
    #[pyo3(get)]
    pub(crate) outer_converged: bool,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

#[pymethods]
impl PyGwResult {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    #[getter]
    fn eps_mf<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.eps_mf)
    }
    #[getter]
    fn eps_qp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.eps_qp)
    }
    /// Exchange self-energy (Ha), over every occupied orbital, frozen ones included.
    #[getter]
    fn sigma_x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.sigma_x)
    }
    #[getter]
    fn sigma_c<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.sigma_c)
    }
    #[getter]
    fn z_factor<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.z_factor)
    }
    fn __repr__(&self) -> String {
        format!(
            "GwResult(ref_energy={:.10}, n_qp={}, outer_converged={})",
            self.ref_energy,
            self.mo_indices.len(),
            self.outer_converged,
        )
    }
    fn __str__(&self) -> String {
        let n_unconverged = self.qp_converged.iter().filter(|&&c| !c).count();
        format!(
            "GW: ref_energy={:.10} Ha, {} QP states, {} unconverged QP, outer_converged={}, {} ev iterations",
            self.ref_energy, self.mo_indices.len(), n_unconverged, self.outer_converged, self.n_ev_iter,
        )
    }
}

/// `method` of `run_gw` / `run_u_gw` (case-insensitive; unknown values are a
/// hard `ValueError`).
fn parse_gw_method(method: Option<&str>) -> PyResult<ferric_gw::GwMethod> {
    use ferric_gw::GwMethod;
    Ok(
        match method.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("g0w0") => GwMethod::G0W0,
            Some("cohsex") => GwMethod::Cohsex,
            Some("evgw0") => GwMethod::EvGw0,
            Some("evgw") => GwMethod::EvGw,
            Some(other) => {
                return Err(crate::errors::input_err(format!(
                "method: unknown value \"{other}\"; expected \"g0w0\", \"cohsex\", \"evgw0\", or \"evgw\""
            )));
            }
        },
    )
}

/// `reference` of the open-shell drivers (`run_u_gw`, `run_u_pdep_rpa`):
/// "uhf" (default) or "rohf", case-insensitive; anything else is a
/// `ValueError` naming `closed_shell_entry`, the driver for an RHF reference.
pub(crate) fn parse_open_shell_reference(
    reference: Option<&str>,
    closed_shell_entry: &str,
) -> PyResult<ferric_scf::Spin> {
    match reference.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("uhf") => Ok(ferric_scf::Spin::Unrestricted),
        Some("rohf") => Ok(ferric_scf::Spin::RestrictedOpen),
        Some(other) => Err(crate::errors::input_err(format!(
            "reference: unknown value \"{other}\"; expected \"uhf\" or \"rohf\" \
             (a closed-shell RHF reference is {closed_shell_entry}'s)"
        ))),
    }
}

/// The PDEP keywords shared by `run_pdep_rpa`, `run_u_pdep_rpa`, `run_gw`,
/// `run_u_gw`, `run_bse_tda`, `run_tdhf_static_polarizability` and the
/// pdep-rpa gradients. Unset ones keep the library's defaults.
#[derive(Default)]
pub(crate) struct PdepArgs<'a> {
    pub(crate) frozen_core: usize,
    pub(crate) n_quad: Option<usize>,
    pub(crate) quadrature: Option<&'a str>,
    pub(crate) u0: Option<f64>,
    pub(crate) trunc_thresh: Option<f64>,
    pub(crate) eigensolver_conv_thresh: Option<f64>,
    pub(crate) chi0_sparsity: Option<&'a str>,
    pub(crate) chi0_backend: Option<&'a str>,
    pub(crate) memory_budget_gb: Option<f64>,
}

impl PdepArgs<'_> {
    /// The configuration of a dRPA run: the elliptic rule by default.
    pub(crate) fn for_rpa(&self) -> PyResult<ferric_rpa::PdepRpaConfig> {
        use ferric_rpa::config::QuadratureConfig;
        self.on(QuadratureConfig::from_keys(
            self.quadrature,
            self.n_quad,
            self.u0,
            QuadratureConfig::elliptic_default(),
        ))
    }

    /// The configuration of W in GW and BSE: the GW grid by default, with the
    /// inverse-dielectric frequency stack the self-energy reads.
    fn for_gw(&self) -> PyResult<ferric_rpa::PdepRpaConfig> {
        Ok(ferric_rpa::PdepRpaConfig {
            need_inv_dielectric_freq: true,
            ..self.on(ferric_gw::quadrature_from_keys(
                self.quadrature,
                self.n_quad,
                self.u0,
            ))?
        })
    }

    fn on(
        &self,
        quadrature: Result<ferric_rpa::config::QuadratureConfig, String>,
    ) -> PyResult<ferric_rpa::PdepRpaConfig> {
        warn_unused_conv_thresh(self.eigensolver_conv_thresh);
        let d = ferric_rpa::PdepRpaConfig::default();
        Ok(ferric_rpa::PdepRpaConfig {
            frozen_core: self.frozen_core,
            trunc_thresh: self.trunc_thresh.unwrap_or(d.trunc_thresh),
            quadrature: quadrature
                .map_err(|e| crate::errors::input_err(format!("quadrature: {e}")))?,
            chi0_sparsity: ferric_rpa::config::Chi0Sparsity::parse_config_str(self.chi0_sparsity)
                .map_err(make_err)?,
            chi0_backend: ferric_rpa::config::Chi0Backend::parse_config_str(self.chi0_backend)
                .map_err(make_err)?,
            memory_budget_bytes: budget_bytes_from_gb(self.memory_budget_gb),
            ..d
        })
    }
}

/// The GW loop config of `run_gw` / `run_u_gw`; frozen core and memory budget
/// are those of the PDEP screening build `pdep`.
fn gw_config(
    method: ferric_gw::GwMethod,
    qp_mos: Option<(usize, usize)>,
    max_ev_iter: Option<usize>,
    ev_conv_thresh: Option<f64>,
    pade_npts: Option<usize>,
    qp_newton_damp: Option<f64>,
    pdep: &ferric_rpa::PdepRpaConfig,
) -> ferric_gw::GwConfig {
    let d = ferric_gw::GwConfig::default();
    ferric_gw::GwConfig {
        method,
        qp_mos: qp_mos.map(|(lo, hi)| lo..hi),
        max_ev_iter: max_ev_iter.unwrap_or(d.max_ev_iter),
        ev_conv_thresh: ev_conv_thresh.unwrap_or(d.ev_conv_thresh),
        pade_npts: pade_npts.unwrap_or(d.pade_npts),
        qp_newton_damp: qp_newton_damp.unwrap_or(d.qp_newton_damp),
        frozen_core: pdep.frozen_core,
        memory_budget_bytes: pdep.memory_budget_bytes,
        ..d
    }
}

/// `cfg` with the real-axis continuation keywords applied: `qp_continuation`
/// is `"contour"` (the default), `"hybrid"` or `"pade"`; `contour_max_w_evals` caps the
/// real-frequency W evaluations per contour-solved state.
fn with_continuation(
    mut cfg: ferric_gw::GwConfig,
    qp_continuation: Option<&str>,
    contour_max_w_evals: Option<usize>,
) -> PyResult<ferric_gw::GwConfig> {
    if let Some(c) = qp_continuation {
        cfg.qp_continuation =
            ferric_gw::QpContinuation::parse(c).map_err(crate::errors::input_err)?;
    }
    if let Some(n) = contour_max_w_evals {
        if n == 0 {
            return Err(crate::errors::input_err(
                "contour_max_w_evals must be positive",
            ));
        }
        cfg.contour_max_w_evals = n;
    }
    Ok(cfg)
}

/// Closed-shell G0W0/COHSEX/evGW0/evGW on an RHF or RKS reference.
///
/// `method`: "g0w0" (default) | "cohsex" | "evgw0" | "evgw" (case-insensitive;
/// unknown values are a hard `ValueError`, matching this repo's strict-config
/// convention elsewhere). `qp_mos`: optional `(lo, hi)` absolute-MO range;
/// unset uses the library default `{HOMO-2..LUMO+2}`. `xc`: `None` (default)
/// runs an HF reference; setting it (e.g. `"pbe"`) runs the closed-shell
/// KS-DFT solver first and folds Σx−vxc into the QP self-consistency (see
/// `ferric_gw::vxc_mo::vxc_diagonal_mo`).
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// `save_reference` / `read_reference` / `reference_file` /
/// `read_reference_other_build`: the reference-file keywords of `run_rimp2`,
/// on the HF reference or the KS one (v_xc is rebuilt from the read density).
/// A KS reference the level-shift ladder converged beyond its first rung is
/// not saved (a warning says so).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_rhf` (`run_dft` with `xc`) solves.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None,
    method=None, xc=None, qp_mos=None,
    max_ev_iter=None, ev_conv_thresh=None, pade_npts=None, qp_newton_damp=None,
    frozen_core=None, n_quad=None, quadrature=None, u0=None,
    trunc_thresh=None, eigensolver_conv_thresh=None,
    k_builder=None, chi0_sparsity=None, memory_budget_gb=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_ri_j_precision=None,scf_df_guess=None, save_reference=None, read_reference=None, reference_file=None, read_reference_other_build=false,
    *, scf_ri_k_local=None, qp_continuation=None, contour_max_w_evals=None, df_j_aux=None, df_k_aux=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gw(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    method: Option<&str>,
    xc: Option<&str>,
    qp_mos: Option<(usize, usize)>,
    max_ev_iter: Option<usize>,
    ev_conv_thresh: Option<f64>,
    pade_npts: Option<usize>,
    qp_newton_damp: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    n_quad: Option<usize>,
    quadrature: Option<&str>,
    u0: Option<f64>,
    trunc_thresh: Option<f64>,
    eigensolver_conv_thresh: Option<f64>,
    k_builder: Option<&str>,
    chi0_sparsity: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_ri_j_precision: Option<&str>,
    scf_df_guess: Option<bool>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    scf_ri_k_local: Option<f64>,
    qp_continuation: Option<&str>,
    contour_max_w_evals: Option<usize>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
) -> PyResult<PyGwResult> {
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set("run_gw", auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    // Reject bad continuation options before any SCF runs or a reference file is written.
    with_continuation(
        ferric_gw::GwConfig::default(),
        qp_continuation,
        contour_max_w_evals,
    )?;
    let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
    let reference_file = ReferenceFile::new(
        "run_gw",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    use ferric_gw::{run_gw_on, vxc_mo::vxc_diagonal_mo_on_grids};
    let _pool = crate::memory_scope::enter(memory_budget_gb);

    let gw_method = parse_gw_method(method)?;

    let pdep_cfg = PdepArgs {
        frozen_core: frozen_core.unwrap_or(0),
        n_quad,
        quadrature,
        u0,
        trunc_thresh,
        eigensolver_conv_thresh,
        chi0_sparsity,
        chi0_backend: None,
        memory_budget_gb,
    }
    .for_gw()?;
    let gw_cfg = with_continuation(
        gw_config(
            gw_method,
            qp_mos,
            max_ev_iter,
            ev_conv_thresh,
            pade_npts,
            qp_newton_damp,
            &pdep_cfg,
        ),
        qp_continuation,
        contour_max_w_evals,
    )?;

    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    // The qp_mos window, the b_full / full-rank stack planes and the
    // screening's entry check, sized from the bases before the reference SCF
    // (`ferric_gw::preflight`).
    ferric_gw::preflight::gw(&dfbs, &pdep_cfg, &gw_cfg).map_err(make_err)?;
    let mol = sys.mol();

    // `scf_ri_j_precision` is read (and parsed) only with a KS reference.
    let ri_j_precision = match xc {
        Some(_) => parse_ri_j_precision(scf_ri_j_precision)?,
        None => None,
    };
    let cfg = rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    let (scf, cfg, vxc_diag, read_from) = if let Some(xc_name) = xc {
        // KS reference through the level-shift ladder (a file stores a
        // first-rung reference only).
        let cfg = ks_reference_config(cfg, xc_name, ri_j_precision, &df_aux)?;
        let df_guess = crate::scf::reference_plan("run_gw", scf_df_guess, &cfg, mol)?;
        let (scf, cfg, read_from) =
            solve_ks_ladder_reference(reference_file.as_ref(), &sys, &cfg, &df_guess)?;
        let scf = scf.into_converged().map_err(make_err)?;
        // v_xc is rebuilt from the (fresh or read) density on the grids of
        // the reference SCF.
        let (diag, _beta) = {
            // The grids this reference SCF ran on.
            let grids = ferric_scf::ks_gradient::KsGradGrids::from_config(&cfg);
            vxc_diagonal_mo_on_grids(
                mol,
                &basis_set.inner,
                xc_name,
                &scf,
                &grids.main,
                &grids.nlc,
                ferric_gw::vxc_mo::JkRoute::of(&cfg),
            )
            .map_err(make_err)?
        };
        (scf, cfg, Some(diag), read_from)
    } else {
        let cfg = df_aux.apply(cfg)?;
        let df_guess = crate::scf::reference_plan("run_gw", scf_df_guess, &cfg, sys.mol())?;
        let (scf, read_from) =
            solve_rhf_reference(reference_file.as_ref(), "run_gw", &sys, &cfg, &df_guess)?;
        (scf, cfg, None, read_from)
    };

    // The closure borrows only Rust values (the prepared system and locals
    // built above), so nothing Python-borrowed crosses the boundary; safe to
    // release the GIL for the expensive GW compute.
    let r = py
        .detach(|| run_gw_on(&dfbs, &scf, vxc_diag.as_ref(), &pdep_cfg, &gw_cfg))
        .map_err(make_err)?;
    if !r.outer_converged {
        eprintln!(
            "warning: {:?} eigenvalue self-consistency did NOT converge in {} \
             iterations (thresh {:.1e}); QP energies are the last sweep",
            gw_cfg.method, r.n_ev_iter, gw_cfg.ev_conv_thresh
        );
    }
    let bad: Vec<usize> = r
        .qp_converged
        .iter()
        .enumerate()
        .filter(|&(_, &c)| !c)
        .map(|(i, _)| r.mo_indices[i])
        .collect();
    if !bad.is_empty() {
        eprintln!(
            "warning: QP Newton solve did not converge for MO(s) {bad:?}; \
             those QP energies are best-effort"
        );
    }
    let certificate_data = ferric_gw::certificate::gw_certificate(
        &with_read_route(
            reference_certificate(mol, &scf, &cfg, &basis_set.inner),
            read_from,
        ),
        &auxbasis.inner.name,
        &pdep_cfg,
        &gw_cfg,
        &r,
    );
    Ok(PyGwResult {
        certificate_data,
        ref_energy: scf.energy,
        mo_indices: r.mo_indices,
        eps_mf: r.eps_mf.to_vec(),
        eps_qp: r.eps_qp.to_vec(),
        sigma_x: r.sigma_x.to_vec(),
        sigma_c: r.sigma_c.to_vec(),
        z_factor: r.z_factor.to_vec(),
        qp_converged: r.qp_converged,
        n_ev_iter: r.n_ev_iter,
        outer_converged: r.outer_converged,
    })
}

// ── U-GW (open-shell: U-G0W0 / U-COHSEX / U-evGW0 / U-evGW) ──
//
// BSE-TDA (`run_bse_tda`) is closed-shell only and wired further down
// (see the "── BSE-TDA ──" section).

#[pyclass(frozen)]
#[pyo3(name = "UGwResult")]
pub(crate) struct PyUGwResult {
    #[pyo3(get)]
    pub(crate) ref_energy: f64,
    /// MO indices (absolute) for which QP energies were computed, shared by
    /// both spin channels.
    #[pyo3(get)]
    pub(crate) mo_indices: Vec<usize>,
    pub(crate) eps_mf_a: Vec<f64>,
    pub(crate) eps_qp_a: Vec<f64>,
    pub(crate) sigma_x_a: Vec<f64>,
    pub(crate) sigma_c_a: Vec<f64>,
    pub(crate) z_factor_a: Vec<f64>,
    pub(crate) eps_mf_b: Vec<f64>,
    pub(crate) eps_qp_b: Vec<f64>,
    pub(crate) sigma_x_b: Vec<f64>,
    pub(crate) sigma_c_b: Vec<f64>,
    pub(crate) z_factor_b: Vec<f64>,
    /// Per-state QP Newton-solve convergence flags, aligned with `mo_indices`
    /// (see `PyGwResult::qp_converged` for the per-flag meaning). Always
    /// all-`true` for COHSEX.
    #[pyo3(get)]
    pub(crate) qp_converged_a: Vec<bool>,
    #[pyo3(get)]
    pub(crate) qp_converged_b: Vec<bool>,
    /// evGW/evGW0 outer eigenvalue self-consistency iteration count (0 for
    /// G0W0/COHSEX).
    #[pyo3(get)]
    pub(crate) n_ev_iter: usize,
    /// Whether the U-evGW/U-evGW0 outer loop met `ev_conv_thresh` within
    /// `max_ev_iter`. Always `true` for U-G0W0/U-COHSEX.
    #[pyo3(get)]
    pub(crate) outer_converged: bool,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

#[pymethods]
impl PyUGwResult {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    #[getter]
    fn eps_mf_a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.eps_mf_a)
    }
    #[getter]
    fn eps_qp_a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.eps_qp_a)
    }
    /// Alpha exchange self-energy (Ha), over every occupied orbital, frozen ones included.
    #[getter]
    fn sigma_x_a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.sigma_x_a)
    }
    #[getter]
    fn sigma_c_a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.sigma_c_a)
    }
    #[getter]
    fn z_factor_a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.z_factor_a)
    }
    #[getter]
    fn eps_mf_b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.eps_mf_b)
    }
    #[getter]
    fn eps_qp_b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.eps_qp_b)
    }
    /// Beta exchange self-energy (Ha), over every occupied orbital, frozen ones included.
    #[getter]
    fn sigma_x_b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.sigma_x_b)
    }
    #[getter]
    fn sigma_c_b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.sigma_c_b)
    }
    #[getter]
    fn z_factor_b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.z_factor_b)
    }
    fn __repr__(&self) -> String {
        format!(
            "UGwResult(ref_energy={:.10}, n_qp={}, outer_converged={})",
            self.ref_energy,
            self.mo_indices.len(),
            self.outer_converged,
        )
    }
    fn __str__(&self) -> String {
        let n_unconverged_a = self.qp_converged_a.iter().filter(|&&c| !c).count();
        let n_unconverged_b = self.qp_converged_b.iter().filter(|&&c| !c).count();
        format!(
            "U-GW: ref_energy={:.10} Ha, {} QP states, unconverged QP: {} alpha/{} beta, outer_converged={}, {} ev iterations",
            self.ref_energy, self.mo_indices.len(), n_unconverged_a, n_unconverged_b, self.outer_converged, self.n_ev_iter,
        )
    }
}

/// Open-shell U-G0W0/U-COHSEX/U-evGW0/U-evGW on a UHF/UKS or ROHF reference.
///
/// `reference`: "uhf" (default) | "rohf" (case-insensitive; unknown values
/// are a hard `ValueError`). `method`/`xc`/`qp_mos`/... mirror `run_gw`'s
/// kwarg shape exactly; `xc` set runs the open-shell Kohn-Sham SCF (UKS, or
/// ROKS with `reference="rohf"`) and passes the per-spin v_xc diagonals to
/// `ferric_gw::run_u_gw`, which puts Σx−vxc inside each spin channel's QP
/// equation (same contract as `run_gw`).
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
/// `scf_mom_after_iter`: `run_uhf`'s `mom_after_iter` (maximum-overlap pinning of the
/// occupied set after this many iterations; default 0, none).
///
/// `save_reference` / `read_reference` / `reference_file` /
/// `read_reference_other_build`: the reference-file keywords of `run_rimp2`
/// on this UHF/ROHF/UKS/ROKS reference (both spin blocks stored; v_xc is
/// rebuilt from the read density).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_uhf` / `run_rohf` (`run_uks` / `run_roks` with `xc`) solves.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None,
    reference=None, method=None, xc=None, qp_mos=None,
    max_ev_iter=None, ev_conv_thresh=None, pade_npts=None, qp_newton_damp=None,
    frozen_core=None, n_quad=None, quadrature=None, u0=None,
    trunc_thresh=None, eigensolver_conv_thresh=None,
    k_builder=None, chi0_sparsity=None, memory_budget_gb=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_ri_j_precision=None,
    save_reference=None, read_reference=None, reference_file=None,
    read_reference_other_build=false,
    *, scf_ri_k_local=None, qp_continuation=None, contour_max_w_evals=None, df_j_aux=None, df_k_aux=None,
    scf_mom_after_iter=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_u_gw(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    reference: Option<&str>,
    method: Option<&str>,
    xc: Option<&str>,
    qp_mos: Option<(usize, usize)>,
    max_ev_iter: Option<usize>,
    ev_conv_thresh: Option<f64>,
    pade_npts: Option<usize>,
    qp_newton_damp: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    n_quad: Option<usize>,
    quadrature: Option<&str>,
    u0: Option<f64>,
    trunc_thresh: Option<f64>,
    eigensolver_conv_thresh: Option<f64>,
    k_builder: Option<&str>,
    chi0_sparsity: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_ri_j_precision: Option<&str>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    scf_ri_k_local: Option<f64>,
    qp_continuation: Option<&str>,
    contour_max_w_evals: Option<usize>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
    scf_mom_after_iter: Option<usize>,
) -> PyResult<PyUGwResult> {
    let mut omitted_aux = None;
    let auxbasis =
        crate::system::correlation_aux_set("run_u_gw", auxbasis, basis_set, mol, &mut omitted_aux)?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    // Reject bad continuation options before any SCF runs or a reference file is written.
    with_continuation(
        ferric_gw::GwConfig::default(),
        qp_continuation,
        contour_max_w_evals,
    )?;
    let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
    let reference_file = ReferenceFile::new(
        "run_u_gw",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    use ferric_gw::{run_u_gw_on, vxc_mo::vxc_diagonal_mo_on_grids};
    let _pool = crate::memory_scope::enter(memory_budget_gb);

    let gw_method = parse_gw_method(method)?;
    let spin = parse_open_shell_reference(reference, "run_gw")?;

    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let mol = sys.mol();

    // `scf_ri_j_precision` is read (and parsed) only with a KS reference.
    let ri_j_precision = match xc {
        Some(_) => parse_ri_j_precision(scf_ri_j_precision)?,
        None => None,
    };
    let mut cfg = rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    cfg.mom_after_iter = scf_mom_after_iter.unwrap_or(0);
    let cfg = match xc {
        Some(xc_name) => ks_reference_config(cfg, xc_name, ri_j_precision, &df_aux)?,
        None => df_aux.apply(cfg)?,
    };
    let (scf, read_from) = solve_open_shell_reference(reference_file.as_ref(), &sys, &cfg, spin)?;
    let vxc_diag = if let Some(xc_name) = xc {
        // The certificate's reference is the SCF as solved (a ROKS reference
        // is graded `rohf`), before the semi-canonical conversion below.
        let ref_cert = with_read_route(
            reference_certificate(mol, &scf, &cfg, &basis_set.inner),
            read_from,
        );
        // ROKS -> semi-canonical per-spin orbitals (what run_u_gw uses
        // internally), so v_xc is diagonalized in the QP equation's own basis;
        // UKS is unchanged.
        let scf = ferric_scf::semicanonical::unrestricted_reference(mol, &scf)
            .map_err(make_err)?
            .into_owned();
        let (diag_a, diag_b) = {
            // The grids this reference SCF ran on.
            let grids = ferric_scf::ks_gradient::KsGradGrids::from_config(&cfg);
            vxc_diagonal_mo_on_grids(
                mol,
                &basis_set.inner,
                xc_name,
                &scf,
                &grids.main,
                &grids.nlc,
                ferric_gw::vxc_mo::JkRoute::of(&cfg),
            )
            .map_err(make_err)?
        };
        (scf, Some((diag_a, diag_b)), ref_cert)
    } else {
        let ref_cert = with_read_route(
            reference_certificate(mol, &scf, &cfg, &basis_set.inner),
            read_from,
        );
        (scf, None, ref_cert)
    };
    let (scf, vxc_diag, reference_cert) = vxc_diag;

    let pdep_cfg = PdepArgs {
        frozen_core: frozen_core.unwrap_or(0),
        n_quad,
        quadrature,
        u0,
        trunc_thresh,
        eigensolver_conv_thresh,
        chi0_sparsity,
        chi0_backend: None,
        memory_budget_gb,
    }
    .for_gw()?;
    let gw_cfg = with_continuation(
        gw_config(
            gw_method,
            qp_mos,
            max_ev_iter,
            ev_conv_thresh,
            pade_npts,
            qp_newton_damp,
            &pdep_cfg,
        ),
        qp_continuation,
        contour_max_w_evals,
    )?;

    let r = run_u_gw_on(
        &dfbs,
        &scf,
        vxc_diag.as_ref().map(|(a, b)| (a, b)),
        &pdep_cfg,
        &gw_cfg,
    )
    .map_err(make_err)?;
    if !r.outer_converged {
        eprintln!(
            "warning: U-{:?} eigenvalue self-consistency did NOT converge in {} \
             iterations (thresh {:.1e}); QP energies are the last sweep",
            gw_cfg.method, r.n_ev_iter, gw_cfg.ev_conv_thresh
        );
    }
    for (spin_label, flags) in [("alpha", &r.qp_converged_a), ("beta", &r.qp_converged_b)] {
        let bad: Vec<usize> = flags
            .iter()
            .enumerate()
            .filter(|&(_, &c)| !c)
            .map(|(i, _)| r.mo_indices[i])
            .collect();
        if !bad.is_empty() {
            eprintln!(
                "warning: QP Newton solve did not converge for {spin_label} MO(s) {bad:?}; \
                 those QP energies are best-effort"
            );
        }
    }
    let certificate_data = ferric_gw::certificate::u_gw_certificate(
        &reference_cert,
        &auxbasis.inner.name,
        &pdep_cfg,
        &gw_cfg,
        &r,
        vxc_diag.is_some(),
    );
    Ok(PyUGwResult {
        certificate_data,
        ref_energy: scf.energy,
        mo_indices: r.mo_indices,
        eps_mf_a: r.eps_mf_a.to_vec(),
        eps_qp_a: r.eps_qp_a.to_vec(),
        sigma_x_a: r.sigma_x_a.to_vec(),
        sigma_c_a: r.sigma_c_a.to_vec(),
        z_factor_a: r.z_factor_a.to_vec(),
        eps_mf_b: r.eps_mf_b.to_vec(),
        eps_qp_b: r.eps_qp_b.to_vec(),
        sigma_x_b: r.sigma_x_b.to_vec(),
        sigma_c_b: r.sigma_c_b.to_vec(),
        z_factor_b: r.z_factor_b.to_vec(),
        qp_converged_a: r.qp_converged_a,
        qp_converged_b: r.qp_converged_b,
        n_ev_iter: r.n_ev_iter,
        outer_converged: r.outer_converged,
    })
}

// ── BSE-TDA (closed-shell singlet excitation energies on a G0W0@HF reference) ──
//
// `run_cis_tda`/`run_bse_c6`/`run_bse_c6_ks` are NOT wired here. `run_cis_tda` is a
// diagnostic-only assembly cross-check (not a production entry point, per
// its own doc comment in `ferric_gw::bse`); the C6 variants give C6 about 63% low.

#[pyclass(frozen)]
#[pyo3(name = "BseResult")]
pub(crate) struct PyBseResult {
    /// Number of occupied / virtual orbitals in the BSE (ia) window
    /// (frozen-core aware).
    #[pyo3(get)]
    pub(crate) nocc: usize,
    #[pyo3(get)]
    pub(crate) nvir: usize,
    /// Singlet excitation energies Ω_n (Hartree), ascending.
    pub(crate) omega: Vec<f64>,
    /// Tamm-Dancoff roots at or below zero (Hartree), ascending.
    pub(crate) nonpositive_roots: Vec<f64>,
    /// GW quasiparticle energies used for the diagonal (Ha), active orbitals
    /// only: entry `p` is MO `frozen_core + p`, the HOMO is `nocc - 1`.
    pub(crate) eps_qp: Vec<f64>,
    /// The eigenproblem solved: `"tda"` (`run_bse_tda`) or `"full"`
    /// (`run_bse_full`, the coupled A/B problem).
    #[pyo3(get)]
    pub(crate) method: String,
    /// Length-gauge oscillator strengths f_n (dimensionless), same ordering
    /// as `omega`. See `ferric_gw::bse::tda_oscillator_strengths` for the
    /// convention (PySCF-cross-checked, see
    /// `crates/ferric-gw/tests/bse_oscillator_strength.rs`).
    pub(crate) oscillator_strength: Vec<f64>,
    /// Absolute MO indices whose G0W0 quasiparticle solve is poorly determined
    /// (Newton did not converge, or the Z renormalization was clamped) and
    /// which still entered the TDA diagonal. Observability only: `omega` is
    /// unaffected, and the measured effect of these MOs on the lowest
    /// excitations is ~4 orders of magnitude below their own uncertainty.
    pub(crate) qp_suspect_mos: Vec<usize>,
    /// The eigensolver that ran: `"dense"` or `"davidson"`.
    #[pyo3(get)]
    pub(crate) solver: String,
    /// Davidson iterations (0 for the dense solver).
    #[pyo3(get)]
    pub(crate) iterations: usize,
    pub(crate) residuals: Vec<f64>,
    /// Dielectric of the PCM response term (`None` in vacuum).
    #[pyo3(get)]
    pub(crate) pcm_response_epsilon: Option<f64>,
    /// Whether the solvent also entered the quasiparticle energies and the
    /// direct term (`pcm_state_specific=True`).
    #[pyo3(get)]
    pub(crate) pcm_state_specific: bool,
    /// Whether that self-energy was the full static COHSEX sum
    /// (`pcm_full_self_energy=True`).
    #[pyo3(get)]
    pub(crate) pcm_full_self_energy: bool,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

impl PyBseResult {
    fn label(&self) -> &'static str {
        match self.method.as_str() {
            "full" => "BSE (full)",
            _ => "BSE-TDA",
        }
    }
}

#[pymethods]
impl PyBseResult {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    #[getter]
    fn omega<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.omega)
    }
    /// Tamm-Dancoff roots at or below zero (Hartree), ascending; the Davidson
    /// solver leaves them out of `omega`.
    #[getter]
    fn nonpositive_roots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.nonpositive_roots)
    }
    /// GW quasiparticle energies used for the diagonal (Ha), active orbitals
    /// only: `eps_qp[p]` is MO `frozen_core + p`, the HOMO is `eps_qp[nocc - 1]`
    /// and the LUMO `eps_qp[nocc]`. A frozen orbital has no entry.
    #[getter]
    fn eps_qp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.eps_qp)
    }
    #[getter]
    fn oscillator_strength<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.oscillator_strength)
    }
    /// Absolute MO indices with a poorly-determined quasiparticle energy on
    /// the TDA diagonal (empty in the healthy case).
    #[getter]
    fn qp_suspect_mos(&self) -> Vec<usize> {
        self.qp_suspect_mos.clone()
    }
    /// Final residual norm of each Davidson root (Ha); empty for the dense solver.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.residuals)
    }
    /// Lowest singlet excitation energy in eV.
    fn lowest_ev(&self) -> f64 {
        self.omega[0] * 27.211_386_245_988
    }
    /// Oscillator strength of the lowest singlet.
    fn lowest_oscillator_strength(&self) -> f64 {
        self.oscillator_strength[0]
    }
    fn __repr__(&self) -> String {
        format!(
            "BseResult(nocc={}, nvir={}, n_excitations={}, solver={:?})",
            self.nocc,
            self.nvir,
            self.omega.len(),
            self.solver,
        )
    }
    fn __str__(&self) -> String {
        let lowest_ev = if self.omega.is_empty() {
            "N/A".to_string()
        } else {
            format!("{:.4}", self.omega[0] * 27.211_386_245_988)
        };
        format!(
            "{}: {} excitations, lowest={} eV, nocc={}, nvir={}",
            self.label(),
            self.omega.len(),
            lowest_ev,
            self.nocc,
            self.nvir,
        )
    }
}

/// The `solver=` of `run_bse_tda` / `run_bse_full`: `None` or `"dense"` builds
/// the dense `(ia)` matrices; `"davidson"` is the matrix-free solver for the
/// lowest `n_roots` roots (default 8).
fn parse_bse_solver(
    solver: Option<&str>,
    n_roots: Option<usize>,
    conv_tol: Option<f64>,
    max_iter: Option<usize>,
) -> PyResult<ferric_gw::bse::BseSolver> {
    use ferric_core::davidson::DavidsonSettings;
    match solver.unwrap_or("dense") {
        "dense" => {
            if n_roots.is_some() || conv_tol.is_some() || max_iter.is_some() {
                return Err(crate::errors::input_err(
                    "n_roots, davidson_conv_tol and davidson_max_iter apply only to solver=\"davidson\" \
                     (the dense solver returns every root)",
                ));
            }
            Ok(ferric_gw::bse::BseSolver::Dense)
        }
        "davidson" => {
            let n_roots = n_roots.unwrap_or(ferric_gw::bse::DEFAULT_DAVIDSON_ROOTS);
            if n_roots == 0 {
                return Err(crate::errors::input_err("n_roots must be at least 1"));
            }
            let mut settings = DavidsonSettings::default();
            if let Some(t) = conv_tol {
                if !(t.is_finite() && t > 0.0) {
                    return Err(crate::errors::input_err(
                        "davidson_conv_tol must be positive",
                    ));
                }
                settings.conv_tol = t;
            }
            if let Some(m) = max_iter {
                if m == 0 {
                    return Err(crate::errors::input_err(
                        "davidson_max_iter must be at least 1",
                    ));
                }
                settings.max_iter = m;
            }
            Ok(ferric_gw::bse::BseSolver::Davidson { n_roots, settings })
        }
        other => Err(crate::errors::input_err(format!(
            "unknown BSE solver {other:?}; expected \"dense\" or \"davidson\""
        ))),
    }
}

/// Defines `run_bse_tda` and `run_bse_full`: one body (one argument list, one
/// `too_many_arguments` allow) over the driver, certificate and message label.
macro_rules! bse_pyfunction {
    ($name:ident, $method:expr, $cert:path, $label:literal, $doc:expr) => {
        #[doc = $doc]
        #[pyfunction]
        #[pyo3(signature = (
            mol, basis_set, auxbasis=None,
            frozen_core=None, n_quad=None, quadrature=None, u0=None,
            trunc_thresh=None, eigensolver_conv_thresh=None,
            k_builder=None, chi0_sparsity=None, memory_budget_gb=None,
            scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None,scf_df_guess=None,
            xc=None, scf_ri_j_precision=None,
            solver=None, n_roots=None, davidson_conv_tol=None, davidson_max_iter=None,
            solvent=None, pcm_solvation="nonequilibrium", pcm_eps_optical=None,
            pcm_lebedev_order=None, pcm_state_specific=false,
            pcm_full_self_energy=false, scf_ri_k_local=None,
            *, df_j_aux=None, df_k_aux=None))]
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(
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
            k_builder: Option<&str>,
            chi0_sparsity: Option<&str>,
            memory_budget_gb: Option<f64>,
            scf_max_iter: Option<usize>,
            scf_energy_conv: Option<f64>,
            scf_density_conv: Option<f64>,
            scf_df_guess: Option<bool>,
            xc: Option<&str>,
            scf_ri_j_precision: Option<&str>,
            solver: Option<&str>,
            n_roots: Option<usize>,
            davidson_conv_tol: Option<f64>,
            davidson_max_iter: Option<usize>,
            solvent: Option<&Bound<'_, PyAny>>,
            pcm_solvation: &str,
            pcm_eps_optical: Option<f64>,
            pcm_lebedev_order: Option<usize>,
            pcm_state_specific: bool,
            pcm_full_self_energy: bool,
            scf_ri_k_local: Option<f64>,
            df_j_aux: Option<crate::AuxArg>,
            df_k_aux: Option<crate::AuxArg>,
        ) -> PyResult<PyBseResult> {
            let mut omitted_aux = None;
            let auxbasis = crate::system::correlation_aux_set(stringify!($name), auxbasis, basis_set, mol, &mut omitted_aux)?;
            let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
            let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
            let bse_solver = parse_bse_solver(solver, n_roots, davidson_conv_tol, davidson_max_iter)?;
            // `solvent=`: the reference SCF is solvated and the response term is added to
            // the kernel, as in `run_tddft`.
            let tddft_pcm = crate::tddft::tddft_pcm_config(
                $label,
                solvent,
                pcm_solvation,
                pcm_eps_optical,
                pcm_lebedev_order,
            )?;
            if pcm_state_specific && tddft_pcm.is_none() {
                return Err(crate::errors::input_err(format!(
                    "{}: pcm_state_specific=True needs solvent=",
                    $label
                )));
            }
            if pcm_full_self_energy && !pcm_state_specific {
                return Err(crate::errors::input_err(format!(
                    "{}: pcm_full_self_energy=True needs pcm_state_specific=True",
                    $label
                )));
            }
            let bse_pcm = tddft_pcm
                .as_ref()
                .map(|p| {
                    ferric_gw::bse_pcm::BsePcm::new(p.pcm.clone(), p.response_epsilon())
                        .map(|b| {
                            b.with_state_specific(pcm_state_specific)
                                .with_full_self_energy(pcm_full_self_energy)
                        })
                })
                .transpose()
                .map_err(make_err)?;
            // `frozen_core="auto"` becomes a number here, against the molecule
            // this call will run on and with its ECP applied.
            let frozen_core =
                crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
            let _pool = crate::memory_scope::enter(memory_budget_gb);

            let fc = frozen_core.unwrap_or(0);
            let pdep_cfg = PdepArgs {
                frozen_core: fc,
                n_quad,
                quadrature,
                u0,
                trunc_thresh,
                eigensolver_conv_thresh,
                chi0_sparsity,
                chi0_backend: None,
                memory_budget_gb,
            }
            .for_gw()?;
            let bse_opts = ferric_gw::bse::BseOptions {
                solver: bse_solver,
                pcm: bse_pcm,
            };

            let sys = prepare(py, mol, basis_set)?;
            let dfbs = prepare_aux(py, &sys, auxbasis)?;
            // The all-active-MO b_full of the G0W0 step, with the dense solver the
            // (ia) matrices, and the screening's entry check, sized before
            // the reference SCF.
            ferric_gw::preflight::bse(
                &dfbs,
                &pdep_cfg,
                fc,
                $method,
                &bse_opts,
            )
            .map_err(make_err)?;
            let mut cfg = rhf_config_conv(
                k_builder,
                budget_bytes_from_gb(memory_budget_gb),
                ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
            )?;
            cfg.pcm = tddft_pcm.as_ref().map(|p| p.pcm.clone());
            // `scf_ri_j_precision` is read (and parsed) only with a KS reference,
            // as in `run_gw`.
            let ri_j_precision = match xc {
                Some(_) => parse_ri_j_precision(scf_ri_j_precision)?,
                None => None,
            };
            // `xc=None`: the RHF reference of the G0W0@HF route. `xc="pbe0"`
            // (any functional `run_dft` knows): a closed-shell KS reference
            // through the level-shift ladder, with the v_mf diagonal built on
            // the grids that SCF ran on, exactly as `run_gw(xc=)` does.
            let (scf, cfg, vxc_diag) = if let Some(xc_name) = xc {
                let cfg = ks_reference_config(cfg, xc_name, ri_j_precision, &df_aux)?;
                let df_guess = crate::scf::reference_plan($label, scf_df_guess, &cfg, sys.mol())?;
                let (scf, cfg, _) =
                    solve_ks_ladder_reference(None, &sys, &cfg, &df_guess)?;
                let scf = scf.into_converged().map_err(make_err)?;
                let (diag, _beta) = {
                    let grids = ferric_scf::ks_gradient::KsGradGrids::from_config(&cfg);
                    ferric_gw::vxc_mo::vxc_diagonal_mo_on_grids(
                        sys.mol(),
                        &basis_set.inner,
                        xc_name,
                        &scf,
                        &grids.main,
                        &grids.nlc,
                        ferric_gw::vxc_mo::JkRoute::of(&cfg),
                    )
                    .map_err(make_err)?
                };
                (scf, cfg, Some(diag))
            } else {
                let cfg = df_aux.apply(cfg)?;
                let df_guess = crate::scf::reference_plan($label, scf_df_guess, &cfg, sys.mol())?;
                let scf = sys
                    .solve_rhf_reference(&cfg, &df_guess)
                    .and_then(ScfResult::into_converged)
                    .map_err(make_err)?;
                (scf, cfg, None)
            };
            let mol = sys.mol();

            let r = ferric_gw::bse::run_bse_solver_on(
                &dfbs,
                &scf,
                vxc_diag.as_ref(),
                $method,
                &bse_opts,
                &pdep_cfg,
                fc,
            )
            .map_err(make_err)?;
            let reference = reference_certificate(mol, &scf, &cfg, &basis_set.inner);
            let certificate_data = match xc {
                Some(_) => ferric_gw::certificate::bse_ks_certificate(
                    &reference,
                    &auxbasis.inner.name,
                    &pdep_cfg,
                    &r,
                ),
                None => $cert(&reference, &auxbasis.inner.name, &pdep_cfg, &r),
            };
            Ok(PyBseResult {
                certificate_data,
                nocc: r.nocc,
                nvir: r.nvir,
                method: r.method.name().to_string(),
                omega: r.omega,
                nonpositive_roots: r.nonpositive_roots,
                eps_qp: r.eps_qp,
                oscillator_strength: r.oscillator_strength,
                qp_suspect_mos: r.qp_suspect_mos,
                solver: r.solver.to_string(),
                iterations: r.iterations,
                residuals: r.residuals,
                pcm_response_epsilon: r.pcm_response_epsilon,
                pcm_state_specific: r.pcm_state_specific,
                pcm_full_self_energy: r.pcm_full_self_energy,
            })
        }
    };
}

bse_pyfunction!(
    run_bse_tda,
    ferric_gw::bse::BseMethod::Tda,
    ferric_gw::certificate::bse_tda_certificate,
    "run_bse_tda",
    r#"BSE-TDA singlet excitation energies on a closed-shell (RHF) reference.

Computes G0W0@HF quasiparticle energies internally for every active MO (so every
particle–hole pair in the active window has a real QP energy), builds the
static-screened TDA matrix, and returns its eigenvalues. Closed-shell
only — `ferric_gw::bse::run_bse_tda` hard-errors on a non-restricted
reference; there is no `reference`/UHF kwarg (mirrors `run_gw`'s HF-only
default path, not `run_u_gw`). Kwargs mirror `run_gw`'s `[rpa]`-equivalent
shape (n_quad/quadrature/u0/trunc_thresh/eigensolver_conv_thresh/
k_builder/chi0_sparsity/memory_budget_gb) plus `frozen_core`, which is
threaded to both the PDEP (W) build and the internal GW self-energy build
for consistency, exactly like the CLI's `"bse-tda"` dispatch arm.
A frozen orbital is absent from W, from the sum over states of the self-energy and
from the `(ia)` space; it gets no quasiparticle energy, so `result.eps_qp[p]` is MO
`frozen_core + p`. The reference SCF stays all-electron, and so does the exchange
self-energy, whose difference from v_xc shifts the quasiparticle energies with `xc`.

`scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).

`df_j_aux` / `df_k_aux`: the reference SCF builds J and K exactly unless these name a fitting
set, in `run_rhf`'s spellings (`"def2-universal-jkfit"`, a `BasisSet`, `"off"`).

With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
`run_rhf` solves.
`frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
Pass `"auto"` for the standard small-core count of this molecule (what
`Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
correlate every occupied orbital.

`xc`: `None` (default) is the G0W0@HF route above. Setting it (e.g. `"pbe0"`, any functional
`run_dft` knows) runs the closed-shell KS-DFT solver first and builds the BSE on that
starting point: G0W0@KS quasiparticle energies (the shift Sigma_x - v_mf inside the QP
equation, v_mf including the exact-exchange part of a hybrid, as `run_gw(xc=)` does), the
KS orbitals, and the RPA screening on the KS energies. The kernel has no exchange-correlation
term of its own. This is a different approximation from the HF route, not a refinement of
it: the starting point moves the excitation energies, typically by an eV or more.
`scf_ri_j_precision` is read only with `xc`. The certificate of an `xc` run is ungraded: the G0W0@KS quasiparticle energies are
checked against PySCF `gw_ac` (H2O, PBE0 and CAM-B3LYP) and the BSE assembly against an
independent numpy BSE (H2O / cc-pVDZ, PBE0), but no excitation energy is compared with a
published BSE code.

`solver`: `None` or `"dense"` (default) builds the dense `(nocc*nvir)^2` matrices and returns every
root (the full problem holds about 9 such matrices). `"davidson"` is matrix-free and returns only
the lowest `n_roots` (default 8): the products never form an `(ia)` matrix. The Coulomb term runs
through the RI factors and the screened exchange through the same factors plus the PDEP modes
(`W = v + sum_a w_a M_a M_a`; `trunc_thresh` truncates the modes), so memory scales with
`(N_aux + N_pdep) * nmo^2` instead of `(nocc*nvir)^2`. The lowest `n_roots` roots and their
oscillator strengths reproduce the dense ones to the iteration's convergence, `davidson_conv_tol`
(residual norm in Ha, default 1e-6) within `davidson_max_iter` (default 100); a root that does not
converge raises. `n_roots`, `davidson_conv_tol` and `davidson_max_iter` are refused with the dense
solver. The result's `solver`, `iterations` and `residuals` say what ran.

`solvent`, `pcm_solvation`, `pcm_eps_optical`, `pcm_lebedev_order`: IEF-PCM implicit solvent, with the
arguments and defaults of `run_tddft` (`solvent` a dielectric constant or a solvent name; nonequilibrium
response at the optical dielectric by default, `pcm_solvation="equilibrium"` at the static one). The
reference SCF is solvated, so the orbitals and the mean-field energies carry the ground-state reaction
field, and the response term of the TDDFT kernel (the singlet `2 L^T Q L` in A and B) is added to the BSE
kernel. By default that is all the solvent does here: the G0W0 self-energy and the screened direct term `(ab|W|ij)`
see no solvent, so this is the exchange-like local-field part of a PCM response only.
`pcm_state_specific=True` adds the rest (it needs `solvent=`): a diagonal polarisation self-energy shift of
every orbital of the window, `eps_qp += Z * Sigma_pol` with `Sigma_pol = -r_pp/2` for occupied and `+r_pp/2` for
virtual orbitals (`r_pp = L_pp^T Q L_pp`, negative; both shrink the gap), and the solvent's screening of the
electron-hole attraction (`-L^T Q L` on `(ab|ij)` in A and `(ib|aj)` in B), all at the response dielectric.
With `Z = 1` (the shifts are weighted by each orbital's `Z`, the direct term is not) they are the polarisation energy of the exciton's difference density. It is a diagonal-in-orbitals
approximation (no off-diagonal self-energy, no frequency dependence of the solvent response, and the
reference's ground-state reaction field is not subtracted from the orbital energies it already shifts).
No BSE+PCM result is compared with another code; the local-field term is the one `run_tddft(solvent=)` has
validated against PySCF, and the dense and `solver="davidson"` routes agree for both models. The certificate
says so. `pcm_full_self_energy=True` (needs `pcm_state_specific=True`) replaces each orbital's n = p self-energy by the full static COHSEX direct sum over the window; `result.pcm_full_self_energy` says which ran. `result.pcm_state_specific` says which model ran. so. `result.pcm_response_epsilon` is the dielectric of the term (`None` in vacuum)."#
);

bse_pyfunction!(
    run_bse_full,
    ferric_gw::bse::BseMethod::Full,
    ferric_gw::certificate::bse_full_certificate,
    "run_bse_full",
    r#"Full (non-Tamm-Dancoff) BSE singlet excitation energies on a closed-shell (RHF)
reference: the coupled A/B problem.

Same arguments, same G0W0@HF quasiparticle energies, same static screened W,
same frozen-core window and same refusals as `run_bse_tda` (they share one
driver, so A is the identical matrix); the difference is the B block that
couples excitations to de-excitations,

    A_ia,jb = (e_a - e_i)^QP d d + 2 (ia|jb) - (ab|W|ij)
    B_ia,jb =                      2 (ia|bj) - (ib|W|aj)

solved in the Casida form (A-B)^1/2 (A+B) (A-B)^1/2 Z = Omega^2 Z, with oscillator
strengths from X+Y normalized to |X|^2 - |Y|^2 = 1. The lowest roots lie below
the TDA ones by the coupling (a few to tens of meV for the small molecules
checked). An A-B that is not positive definite, or an Omega^2 < 0, raises: the
static kernel is unstable on those quasiparticle energies. Dense storage of about
9 (nocc*nvir)^2 doubles.

Returns the same `BseResult` as `run_bse_tda`, with `result.method == "full"`
(`"tda"` for `run_bse_tda`); `run_bse_tda` is unchanged. Validation: the A and B
blocks, the Casida solve and the oscillator strengths match an independent numpy
BSE on the same quasiparticle energies (H2O cc-pVDZ and aug-cc-pVDZ, NH3 cc-pVDZ),
whose A/B/Casida conventions are in turn checked against PySCF `tdscf.TDHF`. There
is no comparison with a published BSE code, so the certificate is ungraded.

`xc`, `scf_ri_j_precision`, `df_j_aux` and `df_k_aux` as for `run_bse_tda`: with `xc` the coupled problem is solved
on G0W0@KS quasiparticle energies and KS orbitals. An unstable kernel raises; on a hybrid
reference that is the usual symptom of leaving the Sigma_x - v_mf shift out, which `xc=`
never does.

`solver`: `None` or `"dense"` (default) builds the dense `(nocc*nvir)^2` matrices and returns every
root (the full problem holds about 9 such matrices). `"davidson"` is matrix-free and returns only
the lowest `n_roots` (default 8): the products never form an `(ia)` matrix. The Coulomb term runs
through the RI factors and the screened exchange through the same factors plus the PDEP modes
(`W = v + sum_a w_a M_a M_a`; `trunc_thresh` truncates the modes), so memory scales with
`(N_aux + N_pdep) * nmo^2` instead of `(nocc*nvir)^2`. The lowest `n_roots` roots and their
oscillator strengths reproduce the dense ones to the iteration's convergence, `davidson_conv_tol`
(residual norm in Ha, default 1e-6) within `davidson_max_iter` (default 100); a root that does not
converge raises. `n_roots`, `davidson_conv_tol` and `davidson_max_iter` are refused with the dense
solver. The result's `solver`, `iterations` and `residuals` say what ran.

`solvent`, `pcm_solvation`, `pcm_eps_optical`, `pcm_lebedev_order`: IEF-PCM implicit solvent, with the
arguments and defaults of `run_tddft` (`solvent` a dielectric constant or a solvent name; nonequilibrium
response at the optical dielectric by default, `pcm_solvation="equilibrium"` at the static one). The
reference SCF is solvated, so the orbitals and the mean-field energies carry the ground-state reaction
field, and the response term of the TDDFT kernel (the singlet `2 L^T Q L` in A and B) is added to the BSE
kernel. By default that is all the solvent does here: the G0W0 self-energy and the screened direct term `(ab|W|ij)`
see no solvent, so this is the exchange-like local-field part of a PCM response only.
`pcm_state_specific=True` adds the rest (it needs `solvent=`): a diagonal polarisation self-energy shift of
every orbital of the window, `eps_qp += Z * Sigma_pol` with `Sigma_pol = -r_pp/2` for occupied and `+r_pp/2` for
virtual orbitals (`r_pp = L_pp^T Q L_pp`, negative; both shrink the gap), and the solvent's screening of the
electron-hole attraction (`-L^T Q L` on `(ab|ij)` in A and `(ib|aj)` in B), all at the response dielectric.
With `Z = 1` (the shifts are weighted by each orbital's `Z`, the direct term is not) they are the polarisation energy of the exciton's difference density. It is a diagonal-in-orbitals
approximation (no off-diagonal self-energy, no frequency dependence of the solvent response, and the
reference's ground-state reaction field is not subtracted from the orbital energies it already shifts).
No BSE+PCM result is compared with another code; the local-field term is the one `run_tddft(solvent=)` has
validated against PySCF, and the dense and `solver="davidson"` routes agree for both models. The certificate
says so. `pcm_full_self_energy=True` (needs `pcm_state_specific=True`) replaces each orbital's n = p self-energy by the full static COHSEX direct sum over the window; `result.pcm_full_self_energy` says which ran. `result.pcm_state_specific` says which model ran. so. `result.pcm_response_epsilon` is the dielectric of the term (`None` in vacuum)."#
);

// ── TDHF/RPAx static polarizability (closed-shell, KS reference) ──
//
// `run_bse_c6`/`run_bse_c6_ks` (the dynamic alpha(iw)/C6 variants of this same
// kernel) are deliberately NOT wired here: C6 from
// alpha(iw) on this kernel stays ~63% low regardless of the HOMO-LUMO gap,
// worse than ferric's production dRPA/PDEP C6 pipeline
// (site/src/reference/validation.md). Only the STATIC
// (omega=0) polarizability is exposed as a production entry point.

#[pyclass(frozen)]
#[pyo3(name = "TdhfStaticPolarizabilityResult")]
pub(crate) struct PyTdhfStaticPolarizabilityResult {
    #[pyo3(get)]
    pub(crate) nocc: usize,
    #[pyo3(get)]
    pub(crate) nvir: usize,
    /// Isotropic average (1/3) Tr(alpha), a.u.
    #[pyo3(get)]
    pub(crate) iso: f64,
    pub(crate) tensor: [[f64; 3]; 3],
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

#[pymethods]
impl PyTdhfStaticPolarizabilityResult {
    #[doc = method_certificate_doc!()]
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    /// Cartesian alpha_ij(0) tensor (3x3, a.u.), i,j in {x,y,z}.
    #[getter]
    fn tensor<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let flat: Vec<f64> = self
            .tensor
            .iter()
            .flat_map(|row| row.iter().copied())
            .collect();
        let arr = Array2::from_shape_vec((3, 3), flat).expect("3x3 tensor is always well-shaped");
        PyArray2::from_array(py, &arr)
    }
    fn __repr__(&self) -> String {
        format!(
            "TdhfStaticPolarizabilityResult(iso={:.6}, nocc={}, nvir={})",
            self.iso, self.nocc, self.nvir,
        )
    }
    fn __str__(&self) -> String {
        format!(
            "TDHF Static Polarizability: iso={:.6} a.u., nocc={}, nvir={}",
            self.iso, self.nocc, self.nvir,
        )
    }
}

/// RPAx@KS **static** polarizability (omega=0) on a closed-shell KS reference.
///
/// **Scope: static polarizability only.** Do not use this method, or its
/// output, for C6/dispersion — see the module doc above and
/// `ferric_gw::bse::run_rpax_static_polarizability`'s doc comment for the
/// full negative-result caveat (site/src/reference/validation.md, "Known
/// limits and negatives": C6 built
/// from this same kernel's dynamic alpha(iw) stays ~63% low regardless of
/// the HOMO-LUMO gap, worse than ferric's production dRPA/PDEP C6 pipeline).
///
/// `xc` is REQUIRED (e.g. `"pbe"`): the path is wired and checked for a KS
/// reference only, so there is no HF-default fallback here (unlike
/// `run_gw`'s `xc=None` HF default). Static alpha is NOT validated: on
/// water/cc-pVDZ/PBE with `scissor=0.36` it is 5.20 a.u. against the DOSD
/// reference 9.64 (46% low). The earlier "9.24 vs 9.64" figure came from
/// `scissor=0.0`, whose tensor had a negative diagonal element, and is
/// retracted. `scissor` (Hartree, default 0.0) is added to every virtual
/// orbital energy before assembling the diagonal — a cheap proxy for
/// widening the KS gap toward a GW-level gap (0.36 Ha matches water's GW gap
/// at PBE/cc-pVDZ). At 0.0 the kernel is often excitonically unstable and
/// the call raises on the resulting negative alpha diagonal; ~0.3-0.4 Ha is
/// the remedy.
/// Other kwargs mirror `run_bse_tda`'s `[rpa]`-equivalent shape (n_quad/
/// quadrature/u0/trunc_thresh/eigensolver_conv_thresh/k_builder/
/// chi0_sparsity/memory_budget_gb) plus `frozen_core`.
///
/// `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the internal reference SCF,
/// with the names and meaning of `run_rhf` (same defaults, but `scf_density_conv` 1e-8).
///
/// With an ECP basis set the ECP is applied to the molecule, so the reference SCF is the one
/// `run_dft` solves.
/// `frozen_core` counts orbitals of the valence occupied space, after the ECP has removed its core.
/// Pass `"auto"` for the standard small-core count of this molecule (what
/// `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it to
/// correlate every occupied orbital.
///
/// `df_j_aux` / `df_k_aux`: density-fitted J / K for the reference SCF, with
/// `run_rhf`'s spellings. Unset is exact four-centre J/K.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis, xc,
    scissor=None, frozen_core=None, n_quad=None, quadrature=None, u0=None,
    trunc_thresh=None, eigensolver_conv_thresh=None,
    k_builder=None, chi0_sparsity=None, memory_budget_gb=None,
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None, scf_ri_j_precision=None,scf_df_guess=None, scf_ri_k_local=None,
    *, df_j_aux=None, df_k_aux=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tdhf_static_polarizability(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    xc: &str,
    scissor: Option<f64>,
    frozen_core: Option<FrozenCoreArg>,
    n_quad: Option<usize>,
    quadrature: Option<&str>,
    u0: Option<f64>,
    trunc_thresh: Option<f64>,
    eigensolver_conv_thresh: Option<f64>,
    k_builder: Option<&str>,
    chi0_sparsity: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    scf_ri_j_precision: Option<&str>,
    scf_df_guess: Option<bool>,
    scf_ri_k_local: Option<f64>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
) -> PyResult<PyTdhfStaticPolarizabilityResult> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_tdhf_static_polarizability",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
    // `frozen_core="auto"` becomes a number here, against the molecule
    // this call will run on and with its ECP applied.
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    use ferric_gw::bse::run_rpax_static_polarizability_on;
    let _pool = crate::memory_scope::enter(memory_budget_gb);

    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let mol = sys.mol();

    // KS reference (required — see doc comment above), same ladder path
    // run_gw's xc branch uses.
    let ri_j_precision = parse_ri_j_precision(scf_ri_j_precision)?;
    let cfg = rhf_config_conv(
        k_builder,
        budget_bytes_from_gb(memory_budget_gb),
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).ri_k_local(scf_ri_k_local),
    )?;
    let cfg = ks_reference_config(cfg, xc, ri_j_precision, &df_aux)?;
    let df_guess =
        crate::scf::reference_plan("run_tdhf_static_polarizability", scf_df_guess, &cfg, mol)?;
    let (scf, cfg) = ks_ladder_reference(&sys, cfg, &df_guess)?;

    let fc = frozen_core.unwrap_or(0);
    // Static screening modes only: no inverse-dielectric frequency stack.
    let pdep_cfg = PdepArgs {
        frozen_core: fc,
        n_quad,
        quadrature,
        u0,
        trunc_thresh,
        eigensolver_conv_thresh,
        chi0_sparsity,
        chi0_backend: None,
        memory_budget_gb,
    }
    .for_rpa()?;

    let r = run_rpax_static_polarizability_on(&dfbs, &scf, &pdep_cfg, fc, scissor.unwrap_or(0.0))
        .map_err(make_err)?;
    let certificate_data = ferric_gw::certificate::tdhf_static_polarizability_certificate(
        &reference_certificate(mol, &scf, &cfg, &basis_set.inner),
        &auxbasis.inner.name,
        &pdep_cfg,
        scissor.unwrap_or(0.0),
    );
    Ok(PyTdhfStaticPolarizabilityResult {
        certificate_data,
        nocc: r.nocc,
        nvir: r.nvir,
        iso: r.iso,
        tensor: r.tensor,
    })
}
