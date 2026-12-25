use crate::CcConfig;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::{self, Reservation};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpace;
use ferric_core::FerricError;
use ferric_scf::ScfResult;
use ferric_tensors::permute_to_owned;
use ndarray::{ArrayD, IxDyn};

/// Orbital counts of a closed-shell RHF reference, `(nocc, nmo)`.
///
/// `nocc` is half of `mol.nelec()`, the doubly occupied count the RHF solver
/// filled. `nelec` counts valence electrons only once
/// [`Molecule::apply_ecp`] has run, which is the electron count the SCF
/// with that basis solved for. The sign of the orbital energies plays no
/// part: the HOMO of an anion in a basis without diffuse functions can lie
/// above zero, and counting `eps < 0` then drops an occupied orbital.
///
/// `nmo` is the number of MO columns the SCF retained. When the overlap
/// has near-null modes, the SCF drops them and pads `mos_r()` back to `nbas`
/// columns with trailing zero columns (orbital energy 1e6); those columns are
/// not orbitals, so the virtual space is `nocc..nmo`.
///
/// # Errors
///
/// An odd or negative electron count (not a closed shell), a density that is
/// not made of the first `nocc` orbitals
/// ([`ferric_scf::occupations::require_occupied_first`]), padding columns that
/// are not trailing, or more occupied orbitals than retained MOs.
pub fn closed_shell_counts(mol: &Molecule, rhf: &ScfResult) -> Result<(usize, usize), FerricError> {
    let nelec = mol.nelec();
    if nelec < 0 || nelec % 2 != 0 {
        return Err(FerricError::General(format!(
            "closed-shell CC needs an even, non-negative electron count; this molecule has {nelec}"
        )));
    }
    ferric_scf::occupations::require_occupied_first(mol, rhf, "coupled cluster")?;
    let nocc = (nelec / 2) as usize;
    let nmo = ferric_core::orbitals::retained_mo_count(rhf.mos_r())?;
    if nocc > nmo {
        return Err(FerricError::General(format!(
            "{nelec} electrons need {nocc} occupied orbitals but the RHF reference retains \
             only {nmo} MOs"
        )));
    }
    Ok((nocc, nmo))
}

/// The closed-shell orbital space of [`closed_shell_counts`] with
/// `frozen_core` orbitals frozen.
///
/// # Errors
///
/// Those of [`closed_shell_counts`], and more frozen orbitals than occupied
/// ones.
pub fn closed_shell_space(
    mol: &Molecule,
    rhf: &ScfResult,
    frozen_core: usize,
) -> Result<OrbitalSpace, FerricError> {
    let (nocc, nmo) = closed_shell_counts(mol, rhf)?;
    OrbitalSpace::checked(nocc, nmo, frozen_core)
}

/// Refuse an SCF that stopped at its iteration limit, for `who`: a closed-shell
/// route that drops the `f_ia` terms (or reads the reference's orbital energies
/// as a Fock diagonal) is only right on stationary orbitals. The same
/// `ScfConvergence` error as the UCCSD route's.
///
/// This is not part of [`closed_shell_counts`]: closed-shell LinLCCD, ADC(2) and
/// the FNO route share that, and each decides for itself.
///
/// # Errors
///
/// `rhf` did not converge.
pub fn require_converged_reference(rhf: &ScfResult) -> Result<(), FerricError> {
    if !rhf.converged {
        return Err(FerricError::ScfConvergence {
            iterations: rhf.iterations,
            last_energy: rhf.energy,
        });
    }
    Ok(())
}

/// [`require_converged_reference`] and a Hartree-Fock stationary point
/// ([`ferric_scf::semicanonical::require_hf_stationary`]: no Kohn-Sham or
/// ROHF/ROKS orbitals) for `who`, a closed-shell CC route that has no `f_ia`
/// terms. Closed-shell LinLCCD takes a Kohn-Sham reference on purpose and calls
/// only the first.
///
/// # Errors
///
/// `rhf` is not a Hartree-Fock stationary point, or did not converge.
pub(crate) fn require_hf_reference(rhf: &ScfResult, who: &str) -> Result<(), FerricError> {
    ferric_scf::semicanonical::require_hf_stationary(rhf, who)?;
    require_converged_reference(rhf)
}

/// The plan of expanding converged spin-block doubles of `blocks` f64 to
/// `t2[i,j,a,b]` over `no2` and `nv2` spin orbitals. Checked before the solve,
/// so a run that could not return its amplitudes stops before it starts;
/// [`commit_expansion`] charges it once the solver's own tensors are gone.
///
/// # Errors
///
/// The expansion is over the budget of `cfg`.
pub(crate) fn expansion_plan(
    what: &str,
    blocks: usize,
    (no2, nv2): (usize, usize),
    cfg: &CcConfig,
) -> Result<MemoryPlan, FerricError> {
    let pool = pool::global();
    let budget =
        crate::ccsd_closed_shell::ladder_budget_bytes(cfg.memory_budget_bytes, pool.as_ref());
    let mut plan =
        MemoryPlan::with_budget_bytes(budget, format!("{what}: amplitudes as spin orbitals"));
    plan.reserve("t2 as solved", blocks, Lifetime::Resident);
    plan.reserve(
        "t2 over spin orbitals",
        no2.saturating_pow(2).saturating_mul(nv2.saturating_pow(2)),
        Lifetime::Resident,
    );
    plan.check()?;
    Ok(plan)
}

/// Charge an [`expansion_plan`] to the process pool, when there is one.
pub(crate) fn commit_expansion(plan: MemoryPlan) -> Result<Reservation, FerricError> {
    match pool::global() {
        Some(pool) => plan.with_pool(&pool).commit(),
        None => plan.commit(),
    }
}

// --- Permutation antisymmetrizers on the i,j,a,b axes of X[i,j,a,b] ---
// Shared by the spin-orbital CCD and CCSD residual builders (ccd.rs, ccsd.rs),
// which apply the same P(ij)/P(ab) projectors to their `[O,O,V,V]` tensors.

// Both swaps go through `permute_to_owned` rather than ndarray's bare
// `as_standard_layout().into_owned()`. The gather is the same; the difference
// is that `permute_to_owned` fans it out over rayon above 64K elements, and
// these run on `[O,O,V,V]` residual tensors — (2·no)²(2·nv)² in the
// spin-orbital drivers — every CC iteration, so they clear that threshold at
// any interesting system size. `einsum.rs` measures this exact strided copy at
// 47% of a comparable contraction at nv=40 and 70% at nv=80: it is
// memory-bandwidth-bound and gets relatively WORSE with size.
//
// Safe by construction: a permutation is pure data movement with no
// accumulation, so every output element is written exactly once with the same
// value regardless of thread count. Bit-identical, unlike a reduction.

/// Swap the i,j axes (0,1) of an `[i,j,a,b]` tensor.
fn swap_ij(x: &ArrayD<f64>) -> ArrayD<f64> {
    permute_to_owned(x.view().permuted_axes(IxDyn(&[1, 0, 2, 3])))
}
/// Swap the a,b axes (2,3) of an `[i,j,a,b]` tensor.
fn swap_ab(x: &ArrayD<f64>) -> ArrayD<f64> {
    permute_to_owned(x.view().permuted_axes(IxDyn(&[0, 1, 3, 2])))
}
/// P(ij) x = x - swap_ij(x)
pub fn p_ij(x: &ArrayD<f64>) -> ArrayD<f64> {
    x - &swap_ij(x)
}
/// P(ab) x = x - swap_ab(x)
pub fn p_ab(x: &ArrayD<f64>) -> ArrayD<f64> {
    x - &swap_ab(x)
}
/// P(ij)P(ab) x = x - swap_ij(x) - swap_ab(x) + swap_ab(swap_ij(x))
pub fn p_ij_ab(x: &ArrayD<f64>) -> ArrayD<f64> {
    let sij = swap_ij(x);
    let sab = swap_ab(x);
    let sijab = swap_ab(&sij);
    x - &sij - &sab + &sijab
}
