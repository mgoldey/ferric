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
    /// The response kernel: `"full"` (the reference's own exchange and f_xc:
    /// CIS / TDHF / TDDFT) or `"hartree"` (Coulomb only, direct RPA).
    #[pyo3(get)]
    pub(crate) kernel: String,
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
    pub(crate) nonpositive_roots: Vec<f64>,
    pub(crate) oscillator_strengths: Vec<f64>,
    pub(crate) certificate_data: ferric_core::certificate::Certificate,
    /// `"nonequilibrium"` or `"equilibrium"` with `solvent=`; `None` in vacuum.
    #[pyo3(get)]
    pub(crate) pcm_solvation: Option<String>,
    /// Static dielectric of the reference's reaction field; `None` in vacuum.
    #[pyo3(get)]
    pub(crate) pcm_epsilon: Option<f64>,
    /// Dielectric of the solvent response term in A and B (`eps_optical` for
    /// nonequilibrium, the static one for equilibrium); `None` in vacuum.
    #[pyo3(get)]
    pub(crate) pcm_epsilon_response: Option<f64>,
    /// Cavity tesserae; `None` in vacuum.
    #[pyo3(get)]
    pub(crate) pcm_n_tesserae: Option<usize>,
    pub(crate) transition_dipoles: Vec<[f64; 3]>,
    /// Per root, `(spin, i, a, weight)` for the up-to-3 pairs with weight
    /// `X_ia^2 - Y_ia^2` above 0.1; `spin` is None on a restricted reference.
    #[pyo3(get)]
    pub(crate) dominant_pairs: Vec<Vec<(Option<String>, usize, usize, f64)>>,
    pub(crate) x_amplitudes: Option<ndarray::Array2<f64>>,
    pub(crate) y_amplitudes: Option<ndarray::Array2<f64>>,
    /// The population analysis behind `hole_weights` / `particle_weights`:
    /// the first scheme `atom_character=` asked for; `None` otherwise.
    #[pyo3(get)]
    pub(crate) atom_partition: Option<String>,
    /// Every scheme asked for, in that order (empty without `atom_character=`).
    #[pyo3(get)]
    pub(crate) atom_partitions: Vec<String>,
    /// `(scheme, hole, particle)` per scheme, in the order asked for.
    pub(crate) atom_weights: Vec<(String, ndarray::Array2<f64>, ndarray::Array2<f64>)>,
    /// Projected peak of the response's own declared tensors, in GB (10^9 B).
    #[pyo3(get)]
    pub(crate) memory_projected_peak_gb: f64,
    /// The ceiling those reservations were checked against, in GB.
    #[pyo3(get)]
    pub(crate) memory_budget_gb: f64,
    /// Whether that ceiling came from `memory_budget_gb=` rather than the
    /// resolver.
    #[pyo3(get)]
    pub(crate) memory_budget_explicit: bool,
    /// The per-term breakdown, largest first.
    #[pyo3(get)]
    pub(crate) memory_plan: String,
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
    fn certificate(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        crate::certificate_dict(py, &self.certificate_data)
    }
    #[getter]
    fn excitation_energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.excitation_energies)
    }
    /// TDA eigenvalues at or below zero, left out of `excitation_energies`: a
    /// negative one means the reference is not the lowest SCF solution. From the Davidson solver,
    /// unconverged upper bounds. Empty for Casida.
    #[getter]
    fn nonpositive_roots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.nonpositive_roots)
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
    /// `<0|r|n>` per root (a.u., origin 0), shape `(n_roots, 3)`; the sign
    /// of each row is arbitrary (the phase of the root).
    #[getter]
    fn transition_dipoles<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        let a = ndarray::Array2::from_shape_fn((self.transition_dipoles.len(), 3), |(n, c)| {
            self.transition_dipoles[n][c]
        });
        numpy::PyArray2::from_owned_array(py, a)
    }
    /// `X`, shape `(n_roots, dim)` (rows `ia = i*nvir + a`, alpha then beta on an
    /// unrestricted reference), with `amplitudes=True`; otherwise None.
    #[getter]
    fn x_amplitudes<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray2<f64>>> {
        self.x_amplitudes
            .as_ref()
            .map(|a| numpy::PyArray2::from_owned_array(py, a.t().to_owned()))
    }
    /// `Y` (Casida; None for TDA), as `x_amplitudes`.
    #[getter]
    fn y_amplitudes<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray2<f64>>> {
        self.y_amplitudes
            .as_ref()
            .map(|a| numpy::PyArray2::from_owned_array(py, a.t().to_owned()))
    }
    /// Per-atom weight of each root's hole density, shape
    /// `(n_roots, n_atoms)`, with `atom_character=`; otherwise None. Each row
    /// sums to 1. With several schemes this is the first one asked for; read
    /// `hole_weights_by_partition` for all of them.
    #[getter]
    fn hole_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray2<f64>>> {
        self.atom_weights
            .first()
            .map(|(_, h, _)| numpy::PyArray2::from_owned_array(py, h.clone()))
    }
    /// Per-atom weight of each root's particle density, as `hole_weights`.
    #[getter]
    fn particle_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray2<f64>>> {
        self.atom_weights
            .first()
            .map(|(_, _, p)| numpy::PyArray2::from_owned_array(py, p.clone()))
    }
    /// `{scheme: hole_weights}` for every scheme `atom_character=` asked for;
    /// `None` without it. The arrays are the same numbers a single-scheme run
    /// gives, bit for bit: the schemes share one response solve.
    #[getter]
    fn hole_weights_by_partition<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, pyo3::types::PyDict>> {
        self.weights_dict(py, true)
    }
    /// `{scheme: particle_weights}`, as `hole_weights_by_partition`.
    #[getter]
    fn particle_weights_by_partition<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, pyo3::types::PyDict>> {
        self.weights_dict(py, false)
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

    /// The hole (`hole = true`) or particle weights of every scheme, keyed by
    /// the scheme's name.
    fn weights_dict<'py>(
        &self,
        py: Python<'py>,
        hole: bool,
    ) -> Option<Bound<'py, pyo3::types::PyDict>> {
        if self.atom_weights.is_empty() {
            return None;
        }
        let d = pyo3::types::PyDict::new(py);
        for (name, h, p) in &self.atom_weights {
            let a = if hole { h } else { p };
            d.set_item(name, numpy::PyArray2::from_owned_array(py, a.clone()))
                .ok()?;
        }
        Some(d)
    }
}

/// The refusals of `kernel="hartree"` (direct RPA): closed-shell, singlet, no PCM response.
fn check_hartree_kernel(
    kernel: ferric_tddft::ResponseKernel,
    unrestricted: bool,
    spin: ferric_tddft::ResponseSpin,
    solvent: bool,
) -> PyResult<()> {
    if kernel != ferric_tddft::ResponseKernel::Hartree {
        return Ok(());
    }
    if unrestricted {
        return Err(crate::errors::input_err(
            "run_tddft: kernel=\"hartree\" (direct RPA) is closed-shell only; an unrestricted \
             reference is refused",
        ));
    }
    if spin == ferric_tddft::ResponseSpin::Triplet {
        return Err(crate::errors::input_err(
            "run_tddft: kernel=\"hartree\" is a singlet model (a triplet has no Coulomb term)",
        ));
    }
    if solvent {
        return Err(crate::errors::input_err(
            "run_tddft: kernel=\"hartree\" is not combined with a PCM response (solvent=)",
        ));
    }
    Ok(())
}

/// Linear response on an RHF/RKS or UHF/UKS reference. functional=None runs on an RHF
///     reference (CIS for method="tda"/"cis", TDHF for "casida"/"rpa"/"tddft"/
///     "tdhf"); a functional converges that KS reference (exact four-centre
///     J and K) and adds the (ia|f_xc|jb) kernel block to A (and B
///     for Casida) on the same grid.
///
///     Grid: the grid_* kwargs and their defaults are run_dft's: 150x434 for a
///     meta-GGA (SCAN, r2SCAN, TPSS, or a hybrid such as TPSSh, M06-2X), 75x302
///     for every other functional. On 75x302 r2SCAN water roots sit up to
///     1.4e-3 eV from a flat 200x974 grid; on 150x434, within 1e-4 eV.
///     With functional=None a grid_* kwarg is a
///     ValueError. TddftResult.grid reports the grid used.
///
///     Range-separated hybrids (e.g. "HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_WB97X")
///     take c_sr, c_lr and omega from libxc; the long-range exchange in the
///     response uses a second RI tensor set fitted in the erf(omega r)/r metric.
///     VV10 functionals raise ValueError (no complete kernel); there is no
///     kernel-less DFT result.
///
///     kernel: "full" (default; the reference's own response: Coulomb, its exact
///     exchange and, for a KS reference, f_xc) or "hartree" (alias "drpa"): the
///     direct RPA / time-dependent Hartree response, A = de + 2(ia|jb),
///     B = 2(ia|jb), with no exact exchange and no f_xc. It runs on the orbitals
///     and orbital energies of the reference (HF with functional=None, KS with
///     functional=...; the functional then sets only the orbitals). method="tda"
///     is the Tamm-Dancoff form, "casida" the full one. This is the polarizability
///     GW screens with, for its excitations. Singlets on a closed-shell reference
///     only: triplet, unrestricted and solvent= raise ValueError. TddftResult.kernel
///     and .fxc_included report it; c_hf, c_lr are 0.
///
///     spin: "singlet" (default) or "triplet" (no Coulomb term, the
///     f_aa - f_ab kernel, oscillator strengths exactly 0). A triplet Casida
///     problem with Omega^2 < 0 (a triplet instability of the reference) raises.
///     Any other value is a ValueError. Coulomb/exchange response
///     integrals are RI over `auxbasis`. `scf_max_iter`, `scf_energy_conv`,
///     `scf_density_conv` set the reference SCF as in `run_rhf` (same defaults,
///     but `scf_density_conv` 1e-8).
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
///     scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
///
///     point_charges / smeared_charges: fixed classical charges around the molecule,
///     the (q, x, y, z) and (q, x, y, z, width) tuples of `run_rhf` (charges in e,
///     coordinates and widths in Bohr, not Angstrom; width as in `run_rhf`). They are
///     added to the reference SCF's core Hamiltonian and reach the roots through its
///     orbitals and orbital energies; the response kernel has no core-Hamiltonian
///     term and is unchanged. This is electrostatic embedding: the electrochromic
///     shift of a chromophore in a fixed field (an aptamer pocket's or a solvent
///     snapshot's partial charges). The charges do not respond to the excitation
///     (no polarizable or PCM response). None or an empty list is the vacuum run,
///     bit for bit, and so is a list of zero charges. TDA and Casida, singlets and
///     triplets, RHF/RKS and UHF/UKS, HF, GGA, hybrid and range-separated hybrid
///     functionals match PySCF `qmmm.mm_charge` to <= 5.2e-7 eV (water, formaldehyde,
///     4-hydroxybenzaldehyde, NH2 / 6-31G, up to 96 charges; see the embedded TDDFT
///     row of the validation page). For a `QmmmSystem`, pass
///     `point_charges=sys.point_charges()` (and `smeared_charges=` for
///     Gaussian-smeared MM sites) with the QM region as `mol`.
///
///     solvent / pcm_solvation / pcm_eps_optical / pcm_lebedev_order: IEF-PCM
///     implicit solvation. `solvent` is a dielectric constant or a solvent name, as in
///     `run_dft` (None = vacuum); `pcm_lebedev_order` as in `run_dft`. The reference SCF
///     carries the static-dielectric reaction field, and the solvent polarisation
///     induced by each transition density is added to A and B (linear-response PCM).
///     pcm_solvation="nonequilibrium" (default, the convention for vertical absorption)
///     builds that term at the optical dielectric: `pcm_eps_optical`, or n^2 of a named
///     solvent (water 1.3328^2 = 1.776). A numeric `solvent` needs `pcm_eps_optical`.
///     "equilibrium" builds it at the static dielectric. Restricted triplets get no
///     kernel term (no charge displacement). No state-specific correction. Roots
///     match PySCF `TDSCFWithSolvent` on PySCF's cavity to <= 2e-5 eV (formaldehyde,
///     4-formylphenolate, the DFHBI phenolate, NH2 / 6-31G; see the TDDFT IEF-PCM
///     row of the validation page). TddftResult.pcm_* report what ran.
///
///     amplitudes: True keeps X (and Y for Casida) per root in
///     TddftResult.x_amplitudes / y_amplitudes (n_roots x dim; large). The
///     transition dipoles and the dominant i -> a pairs are always reported.
///
///     atom_character: "mulliken" or "lowdin", or a sequence of both, adds
///     TddftResult.hole_weights and particle_weights, (n_roots, n_atoms) arrays
///     whose rows sum to 1, so "is this root on atoms 0..30?" needs no second SCF.
///     A sequence reports every scheme in hole_weights_by_partition /
///     particle_weights_by_partition from one response solve, bit-identical to
///     separate single-scheme runs; hole_weights is then the first scheme asked
///     for, and a repeated scheme is ignored. Opt-in: it costs the AO overlap, one
///     S^1/2 for Loewdin, and O(nbasis * nmo^2) per root and scheme. Both
///     partitions are conventions, not observables; see the TDDFT state-character
///     section of the methods page.
///
///     save_reference / read_reference / reference_file / read_reference_other_build:
///     the reference SCF through a file, as on run_rimp2, for each reference
///     above. The functional, grid and range-separation omega are part of the
///     file's identity, and the f_xc kernel is rebuilt from the read density.
///     An RKS reference the level-shift ladder converged beyond its first rung
///     is not saved (a warning says so).
///
///     memory_budget_gb: memory budget in GiB, as in the other drivers. It is the
///     capacity of the shared memory pool for the call, it bounds the reference SCF's
///     RI tensors, and it is the ceiling on the response's declared allocations: the
///     dense (ia, jb) matrices or the Davidson subspace, the RI 3-index build and the
///     f_xc grid values. A run whose response plan exceeds it raises MemoryBudgetError
///     with a per-term breakdown BEFORE the first large allocation, so an over-large job
///     fails in seconds instead of climbing until it is killed. Omitted, the ceiling is
///     the resolved default (FERRIC_MEM_BUDGET_GB, a cgroup limit, or total RAM).
///     TddftResult.memory_projected_peak_gb reports what was declared; it is a lower bound on
///     the process peak, measured at 1.5 to 3.0 times smaller (see the methods page).
///
///     df_j_aux / df_k_aux: density-fitted J / K for the reference SCF, with
///     run_rhf's spellings. Unset is exact four-centre J/K, with and without a
///     functional.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None, functional=None, n_roots=3, method="tda",
    scf_max_iter=None, scf_energy_conv=None, scf_density_conv=None,
    grid_radial=None, grid_angular=None, grid_prune=None, grid_weight_cut=None, scf_ri_j_precision=None,
    solver="auto", spin="singlet", reference="auto", scf_df_guess=None,
    point_charges=None, smeared_charges=None,
    solvent=None, pcm_solvation="nonequilibrium", pcm_eps_optical=None, pcm_lebedev_order=None,
    amplitudes=false, atom_character=None, memory_budget_gb=None,
    save_reference=None, read_reference=None, reference_file=None,
    read_reference_other_build=false, kernel="full", grid_partition=None, scf_ri_k_local=None,
    *, df_j_aux=None, df_k_aux=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tddft(
    py: Python<'_>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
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
    point_charges: Option<Vec<(f64, f64, f64, f64)>>,
    smeared_charges: Option<Vec<(f64, f64, f64, f64, f64)>>,
    solvent: Option<&Bound<'_, PyAny>>,
    pcm_solvation: &str,
    pcm_eps_optical: Option<f64>,
    pcm_lebedev_order: Option<usize>,
    amplitudes: bool,
    atom_character: Option<&Bound<'_, PyAny>>,
    memory_budget_gb: Option<f64>,
    save_reference: Option<String>,
    read_reference: Option<String>,
    reference_file: Option<String>,
    read_reference_other_build: bool,
    kernel: &str,
    grid_partition: Option<&str>,
    scf_ri_k_local: Option<f64>,
    df_j_aux: Option<crate::AuxArg>,
    df_k_aux: Option<crate::AuxArg>,
) -> PyResult<PyTddftResult> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_tddft",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    let scf_ri_k_local = crate::scf::parse_ri_k_local(scf_ri_k_local)?;
    let df_aux = crate::DfAuxKwargs::new(df_j_aux, df_k_aux);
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
    use ferric_tddft::{ResponseKernel, ResponseSpin, TddftConfig, TddftMethod, TddftSolver};
    let kernel = ResponseKernel::parse_config_str(kernel)
        .map_err(|e| crate::errors::input_err_msg(&e, format!("run_tddft: {e}")))?;
    let atom_character = parse_atom_character(atom_character)?;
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

    check_hartree_kernel(kernel, unrestricted, spin, solvent.is_some())?;
    if unrestricted && spin == ResponseSpin::Triplet {
        return Err(crate::errors::input_err(
            "run_tddft: spin=\"triplet\" on an unrestricted reference; its spin-conserving \
             roots are not spin-adapted. Run the default and read TddftResult.s2.",
        ));
    }
    let tddft_pcm = tddft_pcm_config(
        "run_tddft",
        solvent,
        pcm_solvation,
        pcm_eps_optical,
        pcm_lebedev_order,
    )?;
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
    // `kernel="hartree"` never uses f_xc, so only the full kernel needs one.
    if let (Some(xc_name), ferric_tddft::ResponseKernel::Full) = (functional, kernel) {
        ferric_dft::lr_kernel::resolve_response_xc(xc_name, "run_tddft")
            .map_err(crate::errors::input_err)?;
    }
    if functional.is_none()
        && (grid_radial.is_some()
            || grid_angular.is_some()
            || grid_prune.is_some()
            || grid_weight_cut.is_some()
            || grid_partition.is_some())
    {
        return Err(crate::errors::input_err(
            "run_tddft: grid_radial / grid_angular / grid_prune / grid_weight_cut / \
             grid_partition set the Kohn-Sham grid, and functional=None (an HF reference) \
             builds none",
        ));
    }
    // Fixed classical charges are a one-electron operator: they enter the
    // reference SCF's core Hamiltonian (`RhfConfig::external_potential`, the
    // same lowering `run_rhf` / `run_dft` use) and reach the roots through
    // the converged orbitals and orbital energies. The response kernel (A, B)
    // has no h_core term, so `run_tddft_on` is unchanged. None/empty lists
    // are `None`: the vacuum run, bit for bit.
    let mut scf_cfg = RhfConfig::default().with_external_potential(
        build_external_potential_with_smeared(point_charges, smeared_charges, None),
    );
    // The reference is the PCM-solvated SCF (static dielectric); the same
    // ground-state model goes to the response.
    scf_cfg.pcm = tddft_pcm.as_ref().map(|p| p.pcm.clone());
    scf_cfg.three_index_budget_bytes = budget.unwrap_or(0);
    scf_cfg.density_conv = ferric_scf::options::CORRELATED_REFERENCE_DENSITY_CONV;
    let (scf, read_from, grid) = if let Some(xc_name) = functional {
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv)
            .ri_k_local(scf_ri_k_local)
            .apply(&mut scf_cfg);
        scf_cfg = ks_reference_config(
            scf_cfg,
            xc_name,
            parse_ri_j_precision(scf_ri_j_precision)?,
            &df_aux,
        )?;
        let cfg = &mut scf_cfg;
        cfg.dft_grid = resolve_dft_grid_with_cut(
            Some(xc_name),
            grid_radial,
            grid_angular,
            grid_prune,
            grid_weight_cut,
            grid_partition,
        )?;
        let grid = ferric_scf::ks_gradient::KsGradGrids::from_config(cfg).main;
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
        (scf, read_from, Some(grid))
    } else {
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv)
            .ri_k_local(scf_ri_k_local)
            .apply(&mut scf_cfg);
        scf_cfg = df_aux.apply(scf_cfg)?;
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
        (scf, read_from, None)
    };
    let scf = scf.into_converged().map_err(make_err)?;

    let grid_used = grid.as_ref().map(|grid| {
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
        kernel,
        pcm: tddft_pcm,
        atom_character: atom_character.clone(),
        memory_budget_bytes: budget,
        ..Default::default()
    };
    // The closure borrows only Rust values (the prepared system and locals
    // built above), so nothing Python-borrowed crosses the boundary; safe to
    // release the GIL for the TDDFT compute.
    let r = py
        .detach(|| ferric_tddft::run_tddft_on(&dfbs, &scf, &config))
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
            || grid_weight_cut.is_some()
            || grid_partition.is_some(),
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
        kernel: r.kernel.name().to_string(),
        grid: grid_used,
        solver: r.solver.name().to_string(),
        iterations: r.iterations,
        residuals: r.residuals,
        certificate_data,
        pcm_solvation: r.pcm.map(|p| p.solvation.name().to_string()),
        pcm_epsilon: r.pcm.map(|p| p.epsilon),
        pcm_epsilon_response: r.pcm.map(|p| p.epsilon_response),
        pcm_n_tesserae: r.pcm.map(|p| p.n_tesserae),
        transition_dipoles: r.transition_dipoles.clone(),
        dominant_pairs: (0..r.excitation_energies.len())
            .map(|n| {
                r.amplitudes
                    .dominant_pairs(n, 3, 0.1)
                    .into_iter()
                    .map(|e| (e.spin.map(|s| s.name().to_string()), e.occ, e.vir, e.weight))
                    .collect()
            })
            .collect(),
        x_amplitudes: amplitudes.then(|| r.amplitudes.x.clone()),
        y_amplitudes: if amplitudes {
            r.amplitudes.y.clone()
        } else {
            None
        },
        memory_projected_peak_gb: r.memory.projected_peak_gb(),
        memory_budget_gb: r.memory.budget_gb(),
        memory_budget_explicit: r.memory.budget_explicit,
        memory_plan: r.memory.report.clone(),
        atom_partition: r
            .atom_character
            .first()
            .map(|set| set.partition.name().to_string()),
        atom_partitions: r
            .atom_character
            .iter()
            .map(|set| set.partition.name().to_string())
            .collect(),
        atom_weights: r
            .atom_character
            .iter()
            .map(|set| {
                (
                    set.partition.name().to_string(),
                    atom_weight_array(&set.roots, |a| &a.hole),
                    atom_weight_array(&set.roots, |a| &a.particle),
                )
            })
            .collect(),
        excitation_energies: r.excitation_energies,
        nonpositive_roots: r.nonpositive_roots,
        oscillator_strengths: r.oscillator_strengths,
    })
}

/// `atom_character=`: one scheme name, or a sequence of them, in the order
/// given. `None` (and an empty sequence) means the character is not reported.
fn parse_atom_character(
    arg: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<ferric_tddft::AtomPartition>> {
    let Some(obj) = arg else {
        return Ok(Vec::new());
    };
    let names: Vec<String> = if let Ok(one) = obj.extract::<String>() {
        vec![one]
    } else {
        obj.extract::<Vec<String>>().map_err(|_| {
            crate::errors::input_err(
                "run_tddft: atom_character takes \"mulliken\", \"lowdin\", or a list of them",
            )
        })?
    };
    names
        .iter()
        .map(|n| {
            ferric_tddft::AtomPartition::parse_config_str(n)
                .map_err(|e| crate::errors::input_err(format!("run_tddft: atom_character: {e}")))
        })
        .collect()
}

/// One `AtomCharacter` field of every root as an `(n_roots, n_atoms)` array.
fn atom_weight_array(
    character: &[ferric_tddft::AtomCharacter],
    field: impl Fn(&ferric_tddft::AtomCharacter) -> &Vec<f64>,
) -> ndarray::Array2<f64> {
    let n_atoms = character.first().map_or(0, |c| field(c).len());
    ndarray::Array2::from_shape_fn((character.len(), n_atoms), |(n, a)| field(&character[n])[a])
}

/// The `solvent=` kwargs of `run_tddft` as the response's PCM model: the
/// ground-state `PcmConfig` of `run_dft` plus the response dielectric.
pub(crate) fn tddft_pcm_config(
    driver: &str,
    solvent: Option<&Bound<'_, PyAny>>,
    pcm_solvation: &str,
    pcm_eps_optical: Option<f64>,
    pcm_lebedev_order: Option<usize>,
) -> PyResult<Option<ferric_tddft::TddftPcm>> {
    let Some(pcm) = build_pcm_config(solvent, pcm_lebedev_order)? else {
        if pcm_eps_optical.is_some() || pcm_lebedev_order.is_some() {
            return Err(crate::errors::input_err(format!(
                "{driver}: pcm_eps_optical / pcm_lebedev_order configure the solvent; set \
                 solvent= as well"
            )));
        }
        // Still parse the mode, so a typo is an error in vacuum too.
        ferric_tddft::PcmSolvation::parse_mode(pcm_solvation)
            .map_err(|e| crate::errors::input_err(format!("{driver}: pcm_solvation: {e}")))?;
        return Ok(None);
    };
    let name = solvent.and_then(|o| o.extract::<String>().ok());
    ferric_tddft::TddftPcm::from_settings(
        pcm,
        name.as_deref(),
        pcm_eps_optical,
        Some(pcm_solvation),
    )
    .map(Some)
    .map_err(|e| crate::errors::input_err(format!("{driver}: {e}")))
}
