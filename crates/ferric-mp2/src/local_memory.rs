//! The one early memory check of every local (amplitude-threshold) method.
//!
//! Every local route holds the same kinds of planes: the localized spaces,
//! and (on the routes that build the global RI factor through
//! [`crate::lmp2_amplitude::assemble_basis_on_spaces`]) the factor
//! `(P|ia)`, its metric and, while the ragged pairs are assembled, the
//! whitened copy. At ε = 0 the pattern keeps every amplitude, so the ragged
//! pair space is known from the shapes as well. On top of those a method
//! holds its own planes (the dRPA Riccati working sets, the LinLCCD ladder
//! integrals, the OP-MP3 RI source). [`local_memory_check`] charges all of
//! them, at the method's SMALLEST tier, from the shapes alone, so a run that
//! cannot fit is refused before the localization and the integrals, and,
//! from the CLI, before the SCF ([`LocalShapes::pre_scf`]).
//!
//! The method supplies its own part through [`LocalMemoryModel`]; this
//! module owns the shared planes and the verdict, so the rule is written
//! once.
//!
//! ## Never stricter than the run
//!
//! Every plane charged here is allocated by the run, and lives as long as
//! its [`Lifetime`] says, so the charge is a lower bound on the run's peak:
//! the check refuses only a run that cannot fit. Planes whose size depends
//! on the ε pattern at ε > 0 (the ragged pairs, the solver working sets) are
//! NOT charged here; the solvers charge them when the pattern exists, and
//! the PCG gather plan has a plan-free fallback, so they are not part of
//! the smallest tier. A tight budget therefore means the cheapest tier, not
//! a refusal.
//!
//! Before the SCF the virtual count is `nbas - nocc`; a linearly dependent
//! basis retains fewer virtuals, so the pre-SCF figure can exceed the
//! post-SCF one there (the caveat of every pre-SCF correlation check).

use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::BudgetResolution;
use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpace;
use ferric_core::FerricError;
use ferric_scf::ScfResult;

/// The shapes a local run's memory depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalShapes {
    /// Orbital basis functions.
    pub nbas: usize,
    /// Auxiliary (fitting) basis functions.
    pub naux: usize,
    /// Active (correlated) occupied orbitals.
    pub no: usize,
    /// Virtual orbitals (the localized virtual space spans them all).
    pub nv: usize,
}

impl LocalShapes {
    /// Before the SCF: every basis function counts as an orbital
    /// (`nv = nbas - nocc`).
    pub fn pre_scf(
        mol: &Molecule,
        nbas: usize,
        naux: usize,
        frozen_core: usize,
    ) -> Result<Self, FerricError> {
        let space = OrbitalSpace::of_closed_shell(mol, nbas, frozen_core)?;
        Ok(Self {
            nbas,
            naux,
            no: space.nocc,
            nv: space.nvir,
        })
    }

    /// After the SCF: the virtuals the closed-shell reference `rhf` retains
    /// ([`ScfResult::closed_shell_space`]).
    pub fn of_reference(
        mol: &Molecule,
        rhf: &ScfResult,
        naux: usize,
        frozen_core: usize,
    ) -> Result<Self, FerricError> {
        let space = rhf.closed_shell_space(mol, frozen_core)?;
        Ok(Self {
            nbas: rhf.mos_alpha.nrows(),
            naux,
            no: space.nocc,
            nv: space.nvir,
        })
    }
}

/// The integral planes a local route shares with every other method on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalRoute {
    /// The global RI factor of
    /// [`crate::lmp2_amplitude::assemble_basis_on_spaces`]: `(P|ia)` and the
    /// metric for the whole run, the whitened copy while the ragged pairs
    /// are assembled, and the full pattern at ε = 0.
    GlobalFactor,
    /// [`LocalRoute::GlobalFactor`] with per-pair domain fits: no global
    /// whitened copy is formed.
    GlobalFactorDomainFits,
    /// The method builds its own integrals (the local OP-MP3 RI source, the
    /// integral-direct strips): only the localized spaces are shared, the
    /// method charges the rest.
    OwnIntegrals,
}

/// A local method's part of the memory check: its route, its ε and the
/// planes of its smallest tier.
pub trait LocalMemoryModel {
    /// The shared integral planes the method runs on.
    fn route(&self) -> LocalRoute {
        LocalRoute::GlobalFactor
    }

    /// The smallest ε of the run (the largest pattern); 0 keeps every
    /// amplitude.
    fn eps(&self) -> f64;

    /// Declare the planes of the method's SMALLEST tier on `plan` (beside
    /// the shared ones) and name that tier.
    fn reserve_minimum(&self, s: &LocalShapes, plan: &mut MemoryPlan) -> String;

    /// An optional stage whose removal makes a refused run fit `budget_bytes`,
    /// as a sentence for the refusal; `None` when there is none.
    fn way_out(&self, _s: &LocalShapes, _budget_bytes: usize) -> Option<String> {
        None
    }
}

/// The verdict of an admitted check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalAdmission {
    /// The tier the run was charged at.
    pub tier: String,
    /// The bytes that tier needs (the smallest budget the check admits).
    pub need_bytes: usize,
}

/// Bytes of the full ε = 0 ragged pair space for `no` occupied and `nv`
/// virtual orbitals: every ordered pair `(i, j)` holds the whole virtual
/// space (its integral block in f64, the pattern in bytes, four `nv`-long
/// index vectors and the two energy vectors of its denominators), every
/// unique pair one virtual Fock block.
pub fn exact_ragged_bytes(no: usize, nv: usize) -> usize {
    let pairs = no.saturating_mul(no);
    let nv2 = nv.saturating_mul(nv);
    let unique = no.saturating_mul(no + 1) / 2;
    pairs
        .saturating_mul(nv2.saturating_mul(8 + 1).saturating_add(6 * 8 * nv))
        .saturating_add(unique.saturating_mul(nv2).saturating_mul(8))
}

/// f64 of the localized spaces: the occupied and two copies of the virtual
/// coefficients, and the Fock blocks.
pub fn spaces_elems(s: &LocalShapes) -> usize {
    let LocalShapes { nbas, no, nv, .. } = *s;
    nbas.saturating_mul(no.saturating_add(nv.saturating_mul(2)))
        .saturating_add(no.saturating_mul(no))
        .saturating_add(nv.saturating_mul(nv))
}

/// f64 the build of one dressed factor ([`crate::local_pairs::dressed_local_factor`])
/// holds at the least: `(P|ia)`, its whitened copy and the metric, for `ov`
/// occupied-virtual products.
pub fn dressed_factor_elems(naux: usize, ov: usize) -> usize {
    naux.saturating_mul(ov.saturating_mul(2).saturating_add(naux))
}

/// Charge [`dressed_factor_elems`] to the memory pool. Held for as long as the
/// factor, whose metric and first copy are gone by then.
pub fn count_dressed_factor(naux: usize, ov: usize) -> ferric_core::memory::pool::Reservation {
    ferric_core::memory::pool::count_global(
        "dressed RI factor of the local pairs",
        dressed_factor_elems(naux, ov).saturating_mul(8),
    )
}

/// The plan of `model`'s smallest tier on `s`, against `budget_bytes`: the
/// shared planes of its route, then the method's own.
pub fn local_memory_plan(
    who: &str,
    model: &dyn LocalMemoryModel,
    s: &LocalShapes,
    budget_bytes: usize,
) -> (String, MemoryPlan) {
    let LocalShapes { nbas, naux, no, nv } = *s;
    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "{who} local (no={no}, nv={nv}, nbas={nbas}, naux={naux}, eps={:e})",
            model.eps()
        ),
    );
    plan.reserve(
        "localized spaces (occupied and two virtual coefficient copies, Fock blocks)",
        spaces_elems(s),
        Lifetime::Resident,
    );
    let ov = naux.saturating_mul(no).saturating_mul(nv);
    let route = model.route();
    if route != LocalRoute::OwnIntegrals {
        plan.reserve("RI factor (P|ia)", ov, Lifetime::Resident);
        plan.reserve(
            "RI metric (P|Q)",
            naux.saturating_mul(naux),
            Lifetime::Resident,
        );
        if model.eps() == 0.0 {
            plan.reserve_sized(
                "full eps = 0 ragged pair space",
                exact_ragged_bytes(no, nv),
                1,
                Lifetime::Resident,
                1,
            );
        }
    }
    if route == LocalRoute::GlobalFactor {
        plan.reserve(
            "whitened RI factor (during the pair assembly)",
            ov,
            Lifetime::Transient,
        );
    }
    let tier = model.reserve_minimum(s, &mut plan);
    (tier, plan)
}

/// THE early memory check of a local run: refuse, before the localization
/// and any integral, a run whose smallest tier cannot fit `budget` (resolved
/// as everywhere else, [`ferric_core::memory::resolve_budget`]). `who` names
/// the method in the verdict. The refusal names the tier, the bytes it needs
/// against the budget, and the plane breakdown.
pub fn local_memory_check(
    who: &str,
    model: &dyn LocalMemoryModel,
    s: &LocalShapes,
    budget: Option<usize>,
) -> Result<LocalAdmission, FerricError> {
    let have = ferric_core::memory::resolve_budget(budget);
    let (tier, plan) = local_memory_plan(who, model, s, have.bytes);
    let need_bytes = plan.peak_bytes();
    if need_bytes <= have.bytes {
        return Ok(LocalAdmission { tier, need_bytes });
    }
    let way_out = model.way_out(s, have.bytes).unwrap_or_default();
    Err(local_refusal(who, &tier, &plan, &have, &way_out))
}

fn local_refusal(
    who: &str,
    tier: &str,
    plan: &MemoryPlan,
    have: &BudgetResolution,
    way_out: &str,
) -> FerricError {
    FerricError::MemoryExhausted(format!(
        "{who} local: no tier fits the memory budget: the smallest ({tier}) needs {:.3} GB \
         ({} bytes), the budget is {:.3} GB [source: {}]; refused before the localization \
         and the integrals. A larger [local] eps, more frozen core, a smaller aux basis or \
         a larger budget reduce or cover it. {way_out}\n{}",
        plan.peak_bytes() as f64 / 1e9,
        plan.peak_bytes(),
        have.bytes as f64 / 1e9,
        have.source.label(),
        plan.report()
    ))
}

/// The planes [`crate::lmp2_amplitude::assemble_basis_on_spaces`] itself
/// builds, whatever the method and ε: the localized spaces, the RI factor
/// and its metric.
struct BasisPlanes;

impl LocalMemoryModel for BasisPlanes {
    fn route(&self) -> LocalRoute {
        LocalRoute::GlobalFactorDomainFits
    }

    fn eps(&self) -> f64 {
        f64::INFINITY
    }

    fn reserve_minimum(&self, _: &LocalShapes, _: &mut MemoryPlan) -> String {
        "RI factor and metric".into()
    }
}

/// The check the shared basis builder takes before its integrals: the part
/// of [`local_memory_check`] every method on the global RI factor shares, so
/// a caller that reaches the builder without its method's entry check (a
/// caller-supplied virtual space, a library-only method) is still refused
/// before the integrals.
pub fn check_basis_planes(s: &LocalShapes, budget: Option<usize>) -> Result<(), FerricError> {
    local_memory_check("local basis assembly", &BasisPlanes, s, budget).map(drop)
}

/// The bytes `model`'s smallest tier needs on `s`: the smallest budget
/// [`local_memory_check`] admits.
pub fn local_memory_minimum(who: &str, model: &dyn LocalMemoryModel, s: &LocalShapes) -> usize {
    local_memory_plan(who, model, s, usize::MAX).1.peak_bytes()
}

/// Where the file-backable planes of a local method live: [`decide_all`] on
/// `plan` and `wants` (memory when the plan fits, else disk in the wants'
/// order; refused only when even the disk tier does not fit), under the
/// process storage policy, or under the policy a test pinned on this thread
/// with [`with_storage_policy`]. The local methods decide their pair and
/// strip stores through this one call.
///
/// [`decide_all`]: ferric_tensors::store::decide_all
pub fn decide_local_stores(
    plan: &mut MemoryPlan,
    wants: &[ferric_tensors::store::StoreWant],
) -> Result<Vec<ferric_tensors::store::Residency>, FerricError> {
    match STORAGE_OVERRIDE.with(std::cell::Cell::get) {
        Some(policy) => {
            ferric_tensors::store::decide_all_with(plan, wants, policy, None, &mut |_, _| {})
        }
        None => ferric_tensors::store::decide_all(plan, wants),
    }
}

/// The policy [`decide_local_stores`] decides under on this thread.
pub fn local_storage_policy() -> Result<ferric_tensors::store::StoragePolicy, FerricError> {
    match STORAGE_OVERRIDE.with(std::cell::Cell::get) {
        Some(policy) => Ok(policy),
        None => ferric_tensors::store::storage_policy(),
    }
}

thread_local! {
    static STORAGE_OVERRIDE: std::cell::Cell<Option<ferric_tensors::store::StoragePolicy>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with [`decide_local_stores`] on THIS thread under `policy`
/// instead of the process policy. For tests that compare the memory and disk
/// tiers of one run side by side: unlike
/// [`ferric_tensors::store::set_storage_policy`] it does not leak into the
/// other tests of the process. The decision is taken on the driver's calling
/// thread, so call the driver from inside `f`.
#[doc(hidden)]
pub fn with_storage_policy<T>(
    policy: ferric_tensors::store::StoragePolicy,
    f: impl FnOnce() -> T,
) -> T {
    let prev = STORAGE_OVERRIDE.with(|c| c.replace(Some(policy)));
    let out = f();
    STORAGE_OVERRIDE.with(|c| c.set(prev));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(f64, LocalRoute, usize);
    impl LocalMemoryModel for Fixed {
        fn route(&self) -> LocalRoute {
            self.1
        }
        fn eps(&self) -> f64 {
            self.0
        }
        fn reserve_minimum(&self, _: &LocalShapes, plan: &mut MemoryPlan) -> String {
            plan.reserve("method plane", self.2, Lifetime::Transient);
            "fixed".into()
        }
    }

    const S: LocalShapes = LocalShapes {
        nbas: 24,
        naux: 84,
        no: 5,
        nv: 19,
    };

    #[test]
    fn the_minimum_is_admitted_and_one_byte_less_is_refused() {
        for m in [
            Fixed(1e-4, LocalRoute::GlobalFactor, 10),
            Fixed(0.0, LocalRoute::GlobalFactor, 1 << 20),
            Fixed(1e-4, LocalRoute::GlobalFactorDomainFits, 0),
            Fixed(0.0, LocalRoute::OwnIntegrals, 1000),
        ] {
            let need = local_memory_minimum("t", &m, &S);
            let ok = local_memory_check("t", &m, &S, Some(need)).unwrap();
            assert_eq!((ok.need_bytes, ok.tier.as_str()), (need, "fixed"));
            let e = local_memory_check("t", &m, &S, Some(need - 1)).unwrap_err();
            let msg = e.to_string();
            assert!(
                msg.contains("the smallest (fixed)") && msg.contains(&format!("({need} bytes)")),
                "{msg}"
            );
        }
    }

    #[test]
    fn the_whitened_copy_and_the_method_transient_do_not_coexist() {
        let ov = 8 * S.naux * S.no * S.nv;
        let small = local_memory_minimum("t", &Fixed(1e-4, LocalRoute::GlobalFactor, 1), &S);
        let large =
            local_memory_minimum("t", &Fixed(1e-4, LocalRoute::GlobalFactor, 10 * ov / 8), &S);
        assert_eq!(large - small, 10 * ov - ov);
        let fits =
            local_memory_minimum("t", &Fixed(1e-4, LocalRoute::GlobalFactorDomainFits, 1), &S);
        assert_eq!(small - fits, ov - 8);
    }
}
