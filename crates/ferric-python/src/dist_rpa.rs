//! `run_drpa_distributed`: the closed-shell dRPA energy with `B(P|ia)`
//! distributed over MPI ranks (`ferric_rpa::dist_rpa`).

use super::*;
use crate::frozen_core::FrozenCoreArg;
use crate::reference_file::solve_rhf_reference;
use ferric_core::parallel::ParallelContext;
use ferric_rpa::dist_rpa::run_pdep_rpa_energy_mpi;

/// The untruncated closed-shell dRPA@HF energy, `B(P|ia)` cut over the MPI
/// ranks by auxiliary rows. Every rank calls it with the same arguments and
/// gets the same energy; without MPI, or on one rank, it is the serial energy.
#[pyfunction]
#[pyo3(signature = (
    mol, basis_set, auxbasis=None, frozen_core=None, n_quad=None, k_builder=None,
    memory_budget_gb=None, scf_max_iter=None, scf_energy_conv=None,
    scf_density_conv=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_drpa_distributed<'py>(
    py: Python<'py>,
    mol: &PyMolecule,
    basis_set: &PyBasisSet,
    auxbasis: Option<&PyBasisSet>,
    frozen_core: Option<FrozenCoreArg>,
    n_quad: Option<usize>,
    k_builder: Option<&str>,
    memory_budget_gb: Option<f64>,
    scf_max_iter: Option<usize>,
    scf_energy_conv: Option<f64>,
    scf_density_conv: Option<f64>,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let mut omitted_aux = None;
    let auxbasis = crate::system::correlation_aux_set(
        "run_drpa_distributed",
        auxbasis,
        basis_set,
        mol,
        &mut omitted_aux,
    )?;
    const WHO: &str = "run_drpa_distributed";
    if mol.inner.multiplicity != 1 {
        return Err(crate::errors::input_err(format!(
            "{WHO}: closed shell only (multiplicity {}); run_u_pdep_rpa runs on one rank",
            mol.inner.multiplicity
        )));
    }
    if n_quad == Some(0) {
        return Err(crate::errors::input_err(format!(
            "{WHO}: n_quad must be at least 1"
        )));
    }
    let frozen_core = crate::frozen_core::resolve(frozen_core, &mol.inner, &basis_set.inner)?;
    let _pool = crate::memory_scope::enter(memory_budget_gb);
    let budget = budget_bytes_from_gb(memory_budget_gb);
    let mut config = ferric_rpa::exact_drpa_config(frozen_core.unwrap_or(0), budget);
    if let Some(n) = n_quad {
        config.quadrature.n_points = n;
    }
    let sys = prepare(py, mol, basis_set)?;
    let dfbs = prepare_aux(py, &sys, auxbasis)?;
    let scf_config = rhf_config_conv(
        k_builder,
        budget,
        ScfConv::new(scf_max_iter, scf_energy_conv, scf_density_conv),
    )?;
    let df_guess = crate::scf::reference_plan(WHO, None, &scf_config, sys.mol())?;
    let (rhf, _) = solve_rhf_reference(None, WHO, &sys, &scf_config, &df_guess)?;
    let ctx: ParallelContext = *sys.ctx();
    let system = (sys.mol(), sys.basis(), dfbs.basis());
    let op = sys.op();
    let r = crate::parallel::in_mpi(py, || {
        run_pdep_rpa_energy_mpi(&ctx, system, op, &rhf, &config)
    })
    .map_err(make_err)?;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("e_rpa", r.result.e_rpa)?;
    d.set_item("total_energy", rhf.energy + r.result.e_rpa)?;
    d.set_item("ranks", ctx.size)?;
    d.set_item("distributed", r.ring.is_some())?;
    d.set_item("aux_rows", r.ring.map(|g| g.aux_rows))?;
    d.set_item("tier", r.ring.map(|g| crate::blocks::tier_name(g.tier)))?;
    d.set_item("bytes_sent", r.ring.map_or(0, |g| g.bytes_sent))?;
    d.set_item("planned_peak_bytes", r.ring.map(|g| g.planned_peak_bytes))?;
    Ok(d)
}
