//! Agreeing a rank-local outcome over the ranks of an MPI world, before a
//! collective that every rank must enter together.
//!
//! A step that can fail on one rank alone (an engine or shape error, a short
//! pool, a correction term) must not let that rank leave while the others
//! wait in the next collective. `agree_ok` and `agree_plan` settle the
//! outcome in one all-reduce, so a failing rank issues the same collectives
//! as a healthy one and every rank then returns the error.
//!
//! Every vote here is STAGE-TAGGED: the all-reduce carries a tag derived
//! from the call site's name besides the counts, and each rank checks that
//! every rank sent its own tag. Two ranks whose control flow put them at
//! different agreement points (a mis-paired collective) then fail loudly
//! (a panic naming both sides' stage, which aborts the MPI job) instead of
//! reading each other's counts as their own and walking on to a hang. The
//! tag check costs nothing extra: the counts and the tag go in one
//! all-reduce of four doubles. It covers the votes made through this module
//! (these helpers and the RI-J f32 vote, `f32_vote`); other collectives
//! (J/K reductions, broadcasts, `ParallelContext::all_true` called
//! directly) are untagged.

use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;

/// The names of the agreed stages that are also fault-injection sites
/// ([`inject_fault_for_test`]): each is its agreement's tag.
pub mod stage {
    /// The RI-J Coulomb metric of `DfJ::new_for_jk`.
    pub const RI_J_METRIC: &str = "RI-J metric";
    /// An SCF iteration's Fock assembly, after its last J/K collective.
    pub const SCF_FOCK_BUILD: &str = "SCF Fock build";
    /// An SCF iteration's energy stage after V_xc (hook, solvent terms).
    pub const SCF_ENERGY_STAGE: &str = "SCF energy stage";
    /// A geometry step's SCF gradient.
    pub const SCF_GRADIENT: &str = "geometry step: the SCF gradient";
    /// A geometry step's additive correction (D3, MBD, ...).
    pub const GEOMETRY_CORRECTION: &str = "geometry step: the energy correction";
    /// A DF-increments iteration's Fock diagonalization.
    pub const DF_INCREMENTS_DIAG: &str = "DF increments: the Fock diagonalization";
    /// One operator application of the block CPHF solver.
    pub const CPHF_APPLY: &str = "CPHF operator application";
}

/// The tag of a stage name: a 16-bit FNV-1a hash plus one, in `1..=65536`.
/// Small enough that `size * tag^2` is exact in f64 for any rank count up to
/// 2^20, which the mis-pairing check relies on.
fn stage_tag(stage: &str) -> f64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in stage.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    ((h % 65_536) + 1) as f64
}

/// How many ranks of `ctx` set each of `flags` (this rank's own flags on one
/// rank or without a world), in one stage-tagged all-reduce.
///
/// Panics when the ranks were at different stages: with `t` this rank's
/// tag, `Σ_i (t_i − t)² = Σt² − 2tΣt + n t²` is zero exactly when every
/// rank sent `t`, and then `Σt = n t` and `Σt² = n t²`; any other rank's tag
/// makes both checks fail on EVERY rank, so all ranks panic together.
pub(crate) fn tagged_counts(ctx: &ParallelContext, flags: [bool; 2], stage: &str) -> [usize; 2] {
    if !ctx.reduces() {
        return flags.map(usize::from);
    }
    let t = stage_tag(stage);
    let mut v = [
        f64::from(u8::from(flags[0])),
        f64::from(u8::from(flags[1])),
        t,
        t * t,
    ];
    ctx.all_reduce_sum(&mut v);
    let n = ctx.size as f64;
    assert!(
        v[2] == n * t && v[3] == n * t * t,
        "mis-paired rank collective: rank {} voted at stage \"{stage}\" while another rank \
         voted at a different stage (a control-flow bug: the ranks left lockstep)",
        ctx.rank
    );
    [v[0] as usize, v[1] as usize]
}

/// `r` on every rank of `ctx` when it is `Ok` on every rank, else an error
/// on every rank (this rank's own, or one naming the failure elsewhere):
/// one vote, so a step that can fail on one rank alone (an engine or shape
/// error) never leaves that rank out of a collective the others enter. On
/// one rank, or without a world, `r` itself. `what` names the stage (and
/// tags the vote).
pub(crate) fn agree_ok<T>(
    ctx: &ParallelContext,
    r: Result<T, FerricError>,
    what: &str,
) -> Result<T, FerricError> {
    let [failed, _] = tagged_counts(ctx, [r.is_err(), false], what);
    match r {
        Ok(_) if failed > 0 => Err(FerricError::General(format!(
            "{what}: another rank failed (its error is in its own output)"
        ))),
        r => r,
    }
}

/// [`agree_ok`] over `ctx` when there is one, else `r` (a builder with no
/// context is one rank's alone).
pub(crate) fn agree_on<T>(
    ctx: Option<&ParallelContext>,
    r: Result<T, FerricError>,
    what: &str,
) -> Result<T, FerricError> {
    match ctx {
        Some(c) => agree_ok(c, r, what),
        None => r,
    }
}

/// [`agree_ok`] for a step that may also decline (`Ok(None)`): every rank
/// gets its own plan when every rank has one, `Ok(None)` (dropping the plan,
/// and so its pool charge) when some rank declined and none failed, and an
/// error when any rank failed. One collective, as [`agree_ok`].
pub(crate) fn agree_plan<T>(
    ctx: &ParallelContext,
    r: Result<Option<T>, FerricError>,
    what: &str,
) -> Result<Option<T>, FerricError> {
    let [failed, declined] = tagged_counts(ctx, [r.is_err(), matches!(r, Ok(None))], what);
    match r {
        Err(e) => Err(e),
        Ok(_) if failed > 0 => Err(FerricError::General(format!(
            "{what}: another rank failed (its error is in its own output)"
        ))),
        Ok(_) if declined > 0 => Ok(None),
        Ok(plan) => Ok(plan),
    }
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

/// One stage-tagged vote (`tagged_counts`) of `ok` at `stage`: whether
/// every rank voted `true`. Test hook for the MPI test that mis-pairs two
/// stages on purpose.
#[doc(hidden)]
pub fn tagged_vote_for_test(ctx: &ParallelContext, ok: bool, stage: &str) -> bool {
    tagged_counts(ctx, [!ok, false], stage)[0] == 0
}

thread_local! {
    /// The fault sites armed on this thread ([`inject_fault_for_test`]).
    static FAULTS: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Make `fault_point(site)` fail on THIS thread until the guard drops.
/// Test hook for the MPI tests that inject a rank-local failure and check
/// that every rank returns an error instead of hanging.
#[doc(hidden)]
pub fn inject_fault_for_test(site: &'static str) -> FaultGuard {
    FAULTS.with(|f| f.borrow_mut().push(site));
    FaultGuard(site)
}

/// Disarms an [`inject_fault_for_test`] site on drop.
#[doc(hidden)]
pub struct FaultGuard(&'static str);

impl Drop for FaultGuard {
    fn drop(&mut self) {
        FAULTS.with(|f| {
            let mut f = f.borrow_mut();
            if let Some(i) = f.iter().position(|s| *s == self.0) {
                f.remove(i);
            }
        });
    }
}

/// `Err` when a test armed `site` on this thread, else `Ok(())`: a
/// rank-local failure at a named point, for fault-injection tests. A
/// thread-local read, nothing else.
pub(crate) fn fault_point(site: &str) -> Result<(), FerricError> {
    if FAULTS.with(|f| f.borrow().contains(&site)) {
        return Err(FerricError::General(format!(
            "{site}: injected failure (inject_fault_for_test)"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_rank_votes_are_its_own_flags() {
        let one = ParallelContext::for_rank(0, 1);
        assert_eq!(tagged_counts(&one, [true, false], "x"), [1, 0]);
        assert!(agree_ok(&one, Err::<(), _>(FerricError::General("e".into())), "x").is_err());
        assert_eq!(agree_plan(&one, Ok(None::<u8>), "x").unwrap(), None);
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
            stage::DF_INCREMENTS_DIAG,
            stage::CPHF_APPLY,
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

    #[test]
    fn an_armed_fault_point_fails_until_its_guard_drops() {
        assert!(fault_point("site").is_ok());
        let g = inject_fault_for_test("site");
        assert!(fault_point("site").is_err());
        assert!(fault_point("other").is_ok());
        drop(g);
        assert!(fault_point("site").is_ok());
    }
}
