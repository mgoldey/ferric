//! TDDFT binding: moved verbatim from `lib.rs`.

use super::*;

// ── TDDFT (closed-shell linear response) ──

#[pyclass(frozen)]
#[pyo3(name = "TddftResult")]
pub(crate) struct PyTddftResult {
    #[pyo3(get)]
    pub(crate) n_roots: usize,
    #[pyo3(get)]
    pub(crate) method: String,
    /// Exact-exchange fraction used on the `-c_HF` terms; for a
    /// range-separated hybrid the short-range fraction c_sr.
    #[pyo3(get)]
    pub(crate) c_hf: f64,
    /// Long-range exact-exchange fraction (equal to `c_hf` unless the
    /// functional is range-separated).
    #[pyo3(get)]
    pub(crate) c_lr: f64,
    /// Range-separation parameter in bohr^-1 (0 for a global hybrid).
    #[pyo3(get)]
    pub(crate) omega: f64,
    /// Spin of the excited states of a restricted reference: `"singlet"` or
    /// `"triplet"`; `None` on an unrestricted reference (read `s2`).
    #[pyo3(get)]
    pub(crate) spin: Option<String>,
    /// The reference the roots were computed on: `"restricted"` or
    /// `"unrestricted"`.
    #[pyo3(get)]
    pub(crate) reference: String,
    /// `<S^2>` of the reference determinant (0 for a restricted reference).
    #[pyo3(get)]
    pub(crate) s2_reference: f64,
    pub(crate) s2: Vec<f64>,
    /// Whether the (ia|f_xc|jb) kernel block was included (true for every KS
    /// reference, false only for an HF reference).
    #[pyo3(get)]
    pub(crate) fxc_included: bool,
    /// The main grid the KS reference and the f_xc kernel shared, as
    /// `(n_radial, n_angular, prune, weight_cut)` (`prune` is `None` for the
    /// flat grid); `None` for an HF reference.
    #[pyo3(get)]
    pub(crate) grid: Option<(usize, usize, Option<String>, Option<f64>)>,
    /// The eigensolver that ran: `"dense"` or `"davidson"`.
    #[pyo3(get)]
    pub(crate) solver: String,
    /// Davidson iterations (0 for the dense solver).
    #[pyo3(get)]
    pub(crate) iterations: usize,
    pub(crate) residuals: Vec<f64>,
    pub(crate) excitation_energies: Vec<f64>,
    pub(crate) oscillator_strengths: Vec<f64>,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
}

#[pymethods]
impl PyTddftResult {
    /// Validation certificate (see `RhfResult.certificate`): capability
    /// `"tda"` or `"tddft"`, `grade` `"proven_narrow"` capped by the SCF
    /// reference's. A KS run records `response-grid` (the grid the reference
    /// SCF and the f_xc kernel shared, equal to `grid`, and whether it was the
    /// meta-GGA response default) and a meta-GGA run warns that its roots are
    /// grid-sensitive. Every run records `eigensolver` (solver, root count,
    /// largest residual).
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    #[getter]
    fn excitation_energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.excitation_energies)
    }
    /// `<S^2>` of each root, same order as the energies.
    #[getter]
    fn s2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.s2)
    }
    /// Residual norm of each root, same order as the energies.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.residuals)
    }
    #[getter]
    fn oscillator_strengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.oscillator_strengths)
    }
    fn lowest_ev(&self) -> f64 {
        if self.excitation_energies.is_empty() {
            0.0
        } else {
            self.excitation_energies[0] * 27.211_386_245_988
        }
    }
    fn __repr__(&self) -> String {
        format!(
            "TddftResult(method={}, spin={}, n_roots={}, lowest={:.4} eV)",
            self.method,
            self.spin_label(),
            self.n_roots,
            self.lowest_ev(),
        )
    }
    fn __str__(&self) -> String {
        let ha_to_ev = 27.211_386_245_988;
        let mut s = format!(
            "TDDFT {} — {} {} roots:\n",
            self.method,
            self.n_roots,
            self.spin_label()
        );
        for (i, ((&e, &f), &s2)) in self
            .excitation_energies
            .iter()
            .zip(&self.oscillator_strengths)
            .zip(&self.s2)
            .enumerate()
        {
            s += &format!(
                "  {}: {:.6} Ha ({:.4} eV)  f = {:.6}  <S^2> = {:.4}\n",
                i + 1,
                e,
                e * ha_to_ev,
                f,
                s2
            );
        }
        s
    }
}

impl PyTddftResult {
    fn spin_label(&self) -> &str {
        self.spin.as_deref().unwrap_or("unrestricted")
    }
}

/// Linear response on an RHF/RKS or UHF/UKS reference. functional=None runs on an RHF
///     reference (CIS for method="tda"/"cis", TDHF for "casida"/"rpa"/"tddft"/
///     "tdhf"); a functional converges that KS reference (RI-JK,
///     def2-universal-jkfit) and adds the (ia|f_xc|jb) kernel block to A (and B
///     for Casida) on the same grid.
///
///     Grid: the grid_* kwargs mean what they mean in run_dft. With none set, a
///     meta-GGA (SCAN, r2SCAN, TPSS, or a hybrid such as TPSSh, M06-2X) runs
///     on 150x434 nwchem-radial (default
///     weight cut), every other functional on the production 75x110
///     nwchem-radial grid. On 75x110, r2SCAN water roots sit up to 2.1e-3 eV
///     from a flat 150x590 grid; on 150x434, within 1e-4 eV. Any grid_* kwarg
///     replaces that default. With functional=None a grid_* kwarg is a
///     ValueError. TddftResult.grid reports the grid used.
///
///     Range-separated hybrids (e.g. "HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_WB97X")
///     take c_sr, c_lr and omega from libxc; the long-range exchange in the
///     response uses a second RI tensor set fitted in the erf(omega r)/r metric.
///     VV10 functionals raise ValueError (no complete kernel); there is no
///     kernel-less DFT result.
///
///     spin: "singlet" (default) or "triplet" (no Coulomb term, the
///     f_aa - f_ab kernel, oscillator strengths exactly 0). A triplet Casida
///     problem with Omega^2 < 0 (a triplet instability of the reference) raises.
///     Any other value is a ValueError. Coulomb/exchange response
///     integrals are RI over `auxbasis`. `scf_max_iter`, `scf_energy_conv`,
///     `scf_density_conv` set the reference SCF as in `run_rhf` (defaults unchanged
///     when omitted).
///
///     solver: "dense" (full A, B and eigh), "davidson" (matrix-free block
///     Davidson; an unconverged root raises) or "auto" (dense up to
///     nocc*nvir = 200, Davidson above). Any other value is a ValueError.
///     TddftResult.solver and .residuals report what ran.
///
///     reference: "auto" (default: restricted for a singlet molecule, UHF/UKS
///     for multiplicity > 1), "restricted" (alias "rhf"/"rks"; a ValueError on an
///     open-shell molecule) or "unrestricted" (alias "uhf"/"uks"; also accepted
///     for a closed-shell molecule, where the roots are the restricted singlets
///     and triplets together). An unrestricted run solves the spin-conserving
///     alpha/beta problem for every functional class above, including
///     meta-GGAs and hybrid meta-GGAs, reports <S^2> per root in
///     TddftResult.s2, and refuses spin="triplet" with a ValueError. ROHF/ROKS
///     references are not offered.
///
///     With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
///     the one `run_rhf` / `run_uhf` (`run_dft` / `run_uks` with `functional`) solves.
///
///     save_reference / read_reference / reference_file / read_reference_other_build:
///     the reference SCF through a file, as on run_rimp2, for each reference
///     above. The functional, grid and range-separation omega are part of the
///     file's identity, and the f_xc kernel is rebuilt from the read density.
///     An RKS reference the level-shift ladder converged beyond its first rung
///     is not saved (a warning says so).
///
///     memory_budget_gb: memory budget in GiB, as in the other drivers: it bounds
///     the reference SCF's RI tensors and the response's RI blocks, and is the
///     capacity of the shared memory pool for the call. None = FERRIC_MEM_BUDGET_GB,
///     else 0.8 x available memory.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis, functional=None, n_roots=3, method="tda",
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None,
    grid_radial=None, grid_angular=None, grid_prune=None, grid_weight_cut=None, scf_ri_j_precision=None,
    solver="auto", spin="singlet", reference="auto",scf_df_guess=None, memory_budget_gb=None,
    save_reference=None, read_reference=None, reference_file=None,
    read_reference_other_build=false))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tddft(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: &PyBasisSet,
    functional: Option<&str>,
    n_roots: usize,
    method: &str,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
    grid_radial: Option<usize>,
    grid_angular: Option<usize>,
    grid_prune: Option<&str>,
    grid_weight_cut: Option<f64>,
    scf_ri_j_precision: Option<&str>,
    solver: &str,
    spin: &str,
    reference: &str,
    scf_df_guess: Option<bool>,
    memory_budget_gb: Option<f64>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
) -> PyResult<PyTddftResult> {
    use crate::reference_file::{
        solve_ks_ladder_reference, solve_open_shell_reference, solve_rhf_reference,
        with_read_route, ReferenceFile,
    };
    let reference_file = ReferenceFile::new(
        "run_tddft",
        save_reference,
        read_reference,
        reference_file,
        read_reference_other_build,
    )?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let budget = crate::budget_bytes_from_gb(memory_budget_gb);
    use ferric_tddft::{ResponseSpin, TddftConfig, TddftMethod, TddftSolver};
    let solver = TddftSolver::parse_config_str(solver)
        .map_err(|e| crate::errors::input_err_msg(&e, format!("run_tddft: {e}")))?;
    let spin = ResponseSpin::parse_config_str(spin)
        .map_err(|e| crate::errors::input_err_msg(&e, format!("run_tddft: {e}")))?;

    let unrestricted = match reference.to_ascii_lowercase().as_str() {
        "auto" => mol.inner.multiplicity > 1,
        "unrestricted" | "uhf" | "uks" => true,
        "restricted" | "rhf" | "rks" if mol.inner.multiplicity == 1 => false,
        "restricted" | "rhf" | "rks" => {
            return Err(crate::errors::input_err(format!(
                "run_tddft: reference=\"{reference}\" needs a closed-shell molecule; this one has \
                 multiplicity {}",
                mol.inner.multiplicity
            )))
        }
        other => {
            return Err(crate::errors::input_err(format!(
                "run_tddft: reference '{other}' is not one of \"auto\", \"restricted\", \
                 \"unrestricted\""
            )))
        }
    };

    if unrestricted && spin == ResponseSpin::Triplet {
        return Err(crate::errors::input_err(
            "run_tddft: spin=\"triplet\" on an unrestricted reference; its spin-conserving \
             roots are not spin-adapted. Run the default and read TddftResult.s2.",
        ));
    }
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let mol = sys.mol();

    let tddft_method = match method.to_lowercase().as_str() {
        "tda" | "cis" => TddftMethod::Tda,
        "casida" | "rpa" | "tddft" | "tdhf" => TddftMethod::Casida,
        _ => {
            return Err(crate::errors::input_err(format!(
                "Unknown TDDFT method '{method}'; expected 'tda' or 'casida'"
            )))
        }
    };

    // The f_xc kernel is built inside `run_tddft` from `functional` on the
    // SAME grid the KS reference is converged on (the ladder keeps
    // `dft_grid`), and the exact-exchange fraction comes from the same
    // functional. A functional without a complete kernel (VV10, a meta-GGA
    // without one) is refused before the SCF is spent on it.
    if let Some(xc_name) = functional {
        ferric_dft::lr_kernel::resolve_response_xc(xc_name, "run_tddft")
            .map_err(crate::errors::input_err)?;
    }
    if functional.is_none()
        && (grid_radial.is_some()
            || grid_angular.is_some()
            || grid_prune.is_some()
            || grid_weight_cut.is_some())
    {
        return Err(crate::errors::input_err(
            "run_tddft: grid_radial / grid_angular / grid_prune / grid_weight_cut size the \
             Kohn-Sham grid, and functional=None (an HF reference) builds none",
        ));
    }
    let mut scf_cfg = RhfConfig::default();
    scf_cfg.three_index_budget_bytes = budget.unwrap_or(0);
    let (scf, read_from, grid) = if let Some(xc_name) = functional {
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).apply(&mut scf_cfg);
        scf_cfg = ks_jkfit_config(scf_cfg, xc_name, parse_ri_j_precision(scf_ri_j_precision)?);
        let cfg = &mut scf_cfg;
        // Explicit grid kwargs win; with none, a meta-GGA gets the finer
        // response grid, everything else the production grid.
        cfg.dft_grid =
            resolve_dft_grid_with_cut(grid_radial, grid_angular, grid_prune, grid_weight_cut)?
                .or_else(|| ferric_dft::grid::response_default_grid(Some(xc_name)));
        let grid = cfg
            .dft_grid
            .clone()
            .unwrap_or_else(ferric_dft::grid::AtomicGridConfig::production);
        let df_guess = crate::scf::reference_plan_for(
            "run_tddft",
            scf_df_guess,
            cfg,
            sys.mol(),
            unrestricted,
        )?;
        let file = reference_file.as_ref();
        let (scf, read_from) = if unrestricted {
            solve_open_shell_reference(file, &sys, cfg, ferric_scf::Spin::Unrestricted)?
        } else {
            let (scf, _rung_config, read_from) =
                solve_ks_ladder_reference(file, &sys, cfg, &df_guess)?;
            (scf, read_from)
        };
        (scf, read_from, grid)
    } else {
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv).apply(&mut scf_cfg);
        let df_guess = crate::scf::reference_plan_for(
            "run_tddft",
            scf_df_guess,
            &scf_cfg,
            sys.mol(),
            unrestricted,
        )?;
        let file = reference_file.as_ref();
        let (scf, read_from) = if unrestricted {
            solve_open_shell_reference(file, &sys, &scf_cfg, ferric_scf::Spin::Unrestricted)?
        } else {
            solve_rhf_reference(file, "run_tddft", &sys, &scf_cfg, &df_guess)?
        };
        (
            scf,
            read_from,
            ferric_dft::grid::AtomicGridConfig::default(),
        )
    };
    let scf = scf.into_converged().map_err(make_err)?;

    let grid_used = functional.map(|_| {
        (
            grid.n_radial,
            grid.n_angular,
            grid.prune.map(|p| {
                use ferric_dft::prune::PruneScheme as P;
                match p {
                    P::NwchemLike => "nwchem".to_string(),
                    P::NwchemRadial => "nwchem-radial".to_string(),
                    P::Sgx => "sgx".to_string(),
                    P::DefGrid(l) => {
                        use ferric_dft::prune::DefGridLevel as L;
                        let n = match l {
                            L::One => 1,
                            L::Two => 2,
                            L::Three => 3,
                        };
                        format!("defgrid{n}")
                    }
                }
            }),
            grid.weight_cut,
        )
    });
    let config = TddftConfig {
        n_roots,
        method: tddft_method,
        xc: functional.map(str::to_string),
        grid,
        solver,
        spin,
        memory_budget_bytes: budget,
        ..Default::default()
    };
    // The closure borrows only Rust values (the prepared system and locals
    // built above), so nothing Python-borrowed crosses the boundary; safe to
    // release the GIL for the TDDFT compute.
    let r = py
        .allow_threads(|| ferric_tddft::run_tddft_on(&dfbs, &scf, &config))
        .map_err(make_err)?;
    let certificate_data = ferric_tddft::certificate::tddft_certificate(
        &with_read_route(
            reference_certificate(mol, &scf, &scf_cfg, &basis_set.inner),
            read_from,
        ),
        &auxbasis.inner.name,
        &config,
        &r,
        grid_radial.is_some()
            || grid_angular.is_some()
            || grid_prune.is_some()
            || grid_weight_cut.is_some(),
    );

    Ok(PyTddftResult {
        n_roots: r.excitation_energies.len(),
        method: format!("{:?}", r.method),
        c_hf: r.c_hf,
        c_lr: r.c_lr,
        omega: r.omega,
        spin: r.spin.map(|s| s.name().to_string()),
        reference: match r.reference {
            ferric_scf::Spin::Unrestricted => "unrestricted",
            _ => "restricted",
        }
        .to_string(),
        s2_reference: r.s2_reference,
        s2: r.s2,
        fxc_included: r.fxc_included,
        grid: grid_used,
        solver: r.solver.name().to_string(),
        iterations: r.iterations,
        residuals: r.residuals,
        certificate_data,
        excitation_energies: r.excitation_energies,
        oscillator_strengths: r.oscillator_strengths,
    })
}
