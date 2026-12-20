//! The SCF's names for the rank agreements of [`ferric_core::rank_agree`]
//! (votes, settled reductions, fault injection: one definition, there), and
//! the RI-J f32 tier vote.
//!
//! See that module for the rule every collective path here follows: no `?`
//! on a rank-local `Result` between two collectives on a reducing context;
//! the outcome travels into the next collective (a stage-tagged vote, or a
//! settled data reduction that carries it at no extra collective), and a
//! builder whose every collective does so is rank-consistent, so its own
//! `Result` may be `?`-ed before the next collective.

use ferric_core::parallel::ParallelContext;

pub(crate) use ferric_core::rank_agree::{
    agree_choice, agree_ok, agree_on, agree_plan, fault_point, settled_sum_array,
    settled_sum_array_on, tagged_counts,
};
#[doc(hidden)]
pub use ferric_core::rank_agree::{inject_fault_for_test, tagged_vote_for_test, FaultGuard};

/// The names of the agreed stages and settled reductions that are also
/// fault-injection sites ([`inject_fault_for_test`]): each is its
/// agreement's tag, and the stage the error names.
pub mod stage {
    /// The RI-J Coulomb metric of `DfJ::new_for_jk`.
    pub const RI_J_METRIC: &str = "RI-J metric";
    /// An SCF iteration's Fock assembly, after its last J/K collective
    /// (also carries the iteration's interrupt check).
    pub const SCF_FOCK_BUILD: &str = "SCF Fock build";
    /// An SCF iteration's energy stage after V_xc (hook, solvent terms).
    pub const SCF_ENERGY_STAGE: &str = "SCF energy stage";
    /// A geometry step's SCF gradient (also a finite-difference Hessian's
    /// displaced gradient, `frequencies::energy_gradient_and_result`).
    pub const SCF_GRADIENT: &str = "geometry step: the SCF gradient";
    /// A geometry step's additive correction (D3, MBD, ...).
    pub const GEOMETRY_CORRECTION: &str = "geometry step: the energy correction";
    /// A geometry step's basis, prepared basis and Schwarz bounds, before
    /// its SCF (also a finite-difference Hessian's displaced geometry).
    pub const GEOMETRY_SETUP: &str = "geometry step: the basis and Schwarz set-up";
    /// A DF-increments iteration's Fock diagonalization.
    pub const DF_INCREMENTS_DIAG: &str = "DF increments: the Fock diagonalization";
    /// One operator application of the block CPHF solver.
    pub const CPHF_APPLY: &str = "CPHF operator application";
    /// RI-J pass 1: this rank's band of `d_P`, settled in its reduction.
    pub const RI_J_D_P: &str = "RI-J: the d_P reduction";
    /// RI-J pass 2 (the metric solve and this rank's J), settled in the J
    /// reduction.
    pub const RI_J_J: &str = "RI-J: the J reduction";
    /// RI-K: this rank's band of K, settled in its reduction.
    pub const RI_K: &str = "RI-K: the K reduction";
    /// A four-centre J build (DirectJ), settled in its reduction.
    pub const DIRECT_J: &str = "direct J: the J reduction";
    /// A four-centre K build (DirectK), settled in its reduction.
    pub const DIRECT_K: &str = "direct K: the K reduction";
    /// A combined four-centre J/K build (DirectJK, the pooled response
    /// builds), settled in its first reduction.
    pub const DIRECT_JK: &str = "direct J/K: the J/K reduction";
    /// A LinK exchange build, settled in its reduction.
    pub const LINK_K: &str = "LinK: the K reduction";
    /// LinK's fused J+K build (`LinkK::build_jk`), settled in its first
    /// reduction.
    pub const LINK_JK: &str = "LinK: the J/K reduction";
    /// The J/K digest (and anything rank-local before it), agreed at the
    /// first vote of a four-centre build.
    pub const JK_DIGEST: &str = "J/K digest";
    /// `rhf::build_multi_jk`'s shape check and engine pool, before its
    /// build: a fault-injection site only (no vote of its own; a failure
    /// there is cast in the build's first vote, [`JK_DIGEST`]).
    pub const MULTI_JK_SETUP: &str = "multi J/K: the shapes and engine pool";
    /// The Schwarz bounds `rhf::build_multi_jk_screened` computes before its
    /// build: a fault-injection site only (cast in the build's first vote,
    /// [`JK_DIGEST`]).
    pub const MULTI_JK_SCHWARZ: &str = "multi J/K: the Schwarz bounds";
    /// A pool charge of a derivative walk's planes (gradient and Hessian
    /// skeleton / first-order Fock walks): a fault-injection site only. The
    /// walks have no collective; their callers agree their outcome
    /// ([`HESSIAN_LOCAL`], [`SCF_GRADIENT`]).
    pub const WALK_PLANE: &str = "derivative walk: a plane charge";
    /// The rank-local steps of an analytic Hessian between two of its
    /// collectives (skeleton walks, first-order Fock walks, their pool
    /// charges, engine pools), agreed before the next collective.
    pub const HESSIAN_LOCAL: &str = "analytic Hessian: the rank-local steps";
    /// The CPHF lockstep block: its width (the number of blocks, so of J/K
    /// collectives) and its pool charge.
    pub const CPHF_BLOCK: &str = "CPHF: the lockstep block";
    /// Whether the analytic Hessian is available (`hessian = "auto"` falls
    /// back to finite differences when it is not): every rank must take the
    /// same route.
    pub const HESSIAN_AVAILABLE: &str = "analytic Hessian: the availability check";
    /// The RI-K Hessian memory probe of the availability check, against
    /// this rank's own pool: a fault-injection site only (agreed in
    /// [`HESSIAN_AVAILABLE`]).
    pub const RIK_MEMORY_PROBE: &str = "analytic Hessian: the RI-K memory probe";
}

/// The RI-J f32 tier vote over `ctx` (`None`: this rank's answer alone), for
/// `ThreeIndexSource::*_voted`: whether every rank's answer was `true`. A
/// stage-tagged collective, so it can never be read as an [`agree_ok`].
pub(crate) fn f32_vote(ctx: Option<&ParallelContext>) -> impl Fn(bool) -> bool + '_ {
    move |ok| {
        ctx.map_or(ok, |c| {
            tagged_counts(c, [!ok, false], "RI-J f32 tier vote")[0] == 0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::rank_agree::stage_tag;

    #[test]
    fn one_rank_f32_votes_are_its_own() {
        let one = ParallelContext::for_rank(0, 1);
        assert!(f32_vote(Some(&one))(true));
        assert!(!f32_vote(None)(false));
    }

    #[test]
    fn stage_tags_are_small_and_tell_the_used_stages_apart() {
        let stages = [
            "RI-J f32 tier vote",
            "RI-J set-up",
            "pair-major set-up",
            "pair-major MPI set-up",
            "pair-major MPI set-up: the metric factor",
            "aux-major MPI set-up",
            stage::RI_J_METRIC,
            stage::SCF_FOCK_BUILD,
            stage::SCF_ENERGY_STAGE,
            stage::SCF_GRADIENT,
            stage::GEOMETRY_CORRECTION,
            stage::GEOMETRY_SETUP,
            stage::DF_INCREMENTS_DIAG,
            stage::CPHF_APPLY,
            stage::JK_DIGEST,
            stage::HESSIAN_LOCAL,
            stage::CPHF_BLOCK,
            stage::HESSIAN_AVAILABLE,
            "gc kernel",
            "GW QP sweep",
            "GW contour screening",
        ];
        let tags: Vec<f64> = stages.iter().map(|s| stage_tag(s)).collect();
        for (i, &t) in tags.iter().enumerate() {
            assert!((1.0..=65_536.0).contains(&t));
            assert!(
                tags[i + 1..].iter().all(|&u| u != t),
                "{} collides",
                stages[i]
            );
        }
    }
}
