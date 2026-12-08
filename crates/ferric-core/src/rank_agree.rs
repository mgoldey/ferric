//! Agreeing a rank-local outcome over the ranks of an MPI world, before or
//! inside a collective that every rank must enter together.
//!
//! # The rule
//!
//! On a reducing context ([`ParallelContext::reduces`]), a rank-local step
//! that can fail (an engine or shape error, a short memory pool, a disk
//! read, an interrupt, an injected fault) must never let that rank leave
//! while the others wait in the next collective, or pair with a different
//! collective than theirs. So no `?` on a rank-local `Result` stands
//! between two collectives: its outcome travels INTO the next collective,
//! and the `?` comes after it, when every rank holds the same verdict.
//! Two forms carry it:
//!
//! * a **vote** ([`agree_ok`], [`agree_plan`], [`agree_on`] and the boolean
//!   [`ParallelContext::all_true`]): one all-reduce of four doubles
//!   `[count, count, tag, tag²]`, at a point where no data is reduced;
//! * a **settled reduction** ([`settled_sum`], [`settled_sum_array`]): the
//!   data reduction itself carries the outcome, at no extra collective. A
//!   failed rank enters the same reduction with NaN in its first element;
//!   NaN survives any sum (`NaN + x = NaN`, whatever the order MPI picks),
//!   so every rank reads it back and returns an error. A healthy run sends
//!   exactly the bytes it sent before, so its results do not change by a
//!   bit.
//!
//! A builder whose every collective is one of these, with no fallible work
//! after its last one, is RANK-CONSISTENT: its `Result` is the same on every
//! rank, so a caller may `?` it before the next collective.
//!
//! # Stage tags
//!
//! Every vote is STAGE-TAGGED: the all-reduce carries a tag derived from the
//! call site's name besides the counts, and each rank checks that every rank
//! sent its own tag. Two ranks whose control flow put them at different
//! votes (a mis-paired collective) then fail loudly (a panic naming the
//! stage, which aborts the MPI job) instead of reading each other's counts
//! as their own and walking on to a hang. The tag costs nothing extra: the
//! counts and the tag go in one all-reduce of four doubles.
//!
//! The data reductions (J, K, `d_P`, V_xc, ...) and the root broadcasts are
//! NOT tagged. A tag there would need either a second collective per
//! reduction or extra elements in the payload; the latter moves Open MPI's
//! ring-segment boundaries at three or more ranks, which changes the order
//! each element's partials are summed in and so the bits of every reduced
//! matrix. A mis-paired reduction of a different length still fails loudly
//! (MPI's truncation error is fatal); one of the same length is caught at
//! the next tagged vote of the SCF iteration.
//!
//! # Fault injection
//!
//! [`inject_fault_for_test`] arms a named site on the calling thread;
//! [`fault_point`] fails there, and every settled reduction and stage vote
//! tests its own stage name, so a test can fail ONE rank at exactly the
//! point a real rank-local failure would surface and check that every rank
//! returns an error promptly.

use crate::parallel::ParallelContext;
use crate::FerricError;

/// The tag of a stage name: a 16-bit FNV-1a hash plus one, in `1..=65536`.
/// Small enough that `size * tag^2` is exact in f64 for any rank count up to
/// 2^20, which the mis-pairing check relies on.
pub fn stage_tag(stage: &str) -> f64 {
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
pub fn tagged_counts(ctx: &ParallelContext, flags: [bool; 2], stage: &str) -> [usize; 2] {
    try_tagged_counts(ctx, flags, stage).unwrap_or_else(|e| panic!("{e}"))
}

/// [`tagged_counts`] that returns the mis-pairing as an error instead of
/// panicking, for a caller that hands it on (the Python `MpiWorld`
/// collectives raise it as an exception). The verdict is the same on every
/// rank, so every rank returns the error together and the ranks stay in
/// lockstep: the all-reduce itself completed on all of them.
pub fn try_tagged_counts(
    ctx: &ParallelContext,
    flags: [bool; 2],
    stage: &str,
) -> Result<[usize; 2], FerricError> {
    if !ctx.reduces() {
        return Ok(flags.map(usize::from));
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
    if v[2] != n * t || v[3] != n * t * t {
        return Err(FerricError::General(format!(
            "mis-paired rank collective: rank {} voted at stage \"{stage}\" while another \
             rank voted at a different stage (a control-flow bug: the ranks left lockstep)",
            ctx.rank
        )));
    }
    Ok([v[0] as usize, v[1] as usize])
}

/// The error a healthy rank returns when another rank's step failed.
fn elsewhere(what: &str) -> FerricError {
    FerricError::General(format!(
        "{what}: another rank failed (its error is in its own output)"
    ))
}

/// `r` with an armed [`fault_point`] at `what` turned into this rank's error.
fn with_fault<T>(r: Result<T, FerricError>, what: &str) -> Result<T, FerricError> {
    r.and_then(|v| fault_point(what).map(|()| v))
}

/// `r` on every rank of `ctx` when it is `Ok` on every rank, else an error
/// on every rank (this rank's own, or one naming the failure elsewhere):
/// one vote, so a step that can fail on one rank alone never leaves that
/// rank out of a collective the others enter. On one rank, or without a
/// world, `r` itself. `what` names the stage, tags the vote, and is a
/// fault-injection site.
pub fn agree_ok<T>(
    ctx: &ParallelContext,
    r: Result<T, FerricError>,
    what: &str,
) -> Result<T, FerricError> {
    let r = with_fault(r, what);
    let [failed, _] = tagged_counts(ctx, [r.is_err(), false], what);
    match r {
        Ok(_) if failed > 0 => Err(elsewhere(what)),
        r => r,
    }
}

/// [`agree_ok`] over `ctx` when there is one, else `r` (a builder with no
/// context is one rank's alone; the fault site still applies).
pub fn agree_on<T>(
    ctx: Option<&ParallelContext>,
    r: Result<T, FerricError>,
    what: &str,
) -> Result<T, FerricError> {
    match ctx {
        Some(c) => agree_ok(c, r, what),
        None => with_fault(r, what),
    }
}

/// [`agree_ok`] for a step that may also decline (`Ok(None)`): every rank
/// gets its own plan when every rank has one, `Ok(None)` (dropping the plan,
/// and so its pool charge) when some rank declined and none failed, and an
/// error when any rank failed. One collective, as [`agree_ok`].
pub fn agree_plan<T>(
    ctx: &ParallelContext,
    r: Result<Option<T>, FerricError>,
    what: &str,
) -> Result<Option<T>, FerricError> {
    let r = with_fault(r, what);
    let [failed, declined] = tagged_counts(ctx, [r.is_err(), matches!(r, Ok(None))], what);
    match r {
        Err(e) => Err(e),
        Ok(_) if failed > 0 => Err(elsewhere(what)),
        Ok(_) if declined > 0 => Ok(None),
        Ok(plan) => Ok(plan),
    }
}

/// A rank-local binary choice `r` settled over the ranks of `ctx` in one
/// vote: `Ok(Some(c))` when every rank chose `c`, `Ok(None)` when the ranks
/// chose differently (the caller says why that is an error or what to do),
/// and an error on every rank when any rank failed to choose. `what` names
/// the stage, tags the vote, and is a fault-injection site.
pub fn agree_choice(
    ctx: &ParallelContext,
    r: Result<bool, FerricError>,
    what: &str,
) -> Result<Option<bool>, FerricError> {
    let r = with_fault(r, what);
    let [failed, chose] = tagged_counts(ctx, [r.is_err(), matches!(r, Ok(true))], what);
    let n = if ctx.reduces() { ctx.size } else { 1 };
    match r {
        Err(e) => Err(e),
        Ok(_) if failed > 0 => Err(elsewhere(what)),
        Ok(c) => Ok((chose == 0 || chose == n).then_some(c)),
    }
}

/// Sum `data` over the ranks of `ctx` (MPI_SUM, in place) and settle this
/// rank's `local` outcome in the SAME collective: `Ok` on every rank when
/// every rank's `local` was `Ok`, else an error on every rank (this rank's
/// own, or one naming the failure elsewhere). A rank whose `local` failed
/// still enters the reduction, with NaN in `data[0]`; every rank reads NaN
/// back in `data[0]` and fails. `data` holds no meaningful values after an
/// error.
///
/// No collective is added and a healthy run sends the same bytes as a plain
/// [`ParallelContext::all_reduce_sum`], so its result is bit-identical. A
/// reduced NaN in `data[0]` from a healthy run is an error too (nothing an
/// SCF reduces is meaningful with it). Without a reducing world, `local`
/// itself and `data` untouched. Every rank must pass the same length; an
/// empty `data` has nowhere to carry the outcome and takes an [`agree_ok`]
/// vote instead. `what` names the stage and is a fault-injection site.
pub fn settled_sum(
    ctx: &ParallelContext,
    local: Result<(), FerricError>,
    data: &mut [f64],
    what: &str,
) -> Result<(), FerricError> {
    let local = with_fault(local, what);
    if !ctx.reduces() {
        return local;
    }
    let Some(first) = data.first_mut() else {
        return agree_ok(ctx, local, what);
    };
    if local.is_err() {
        *first = f64::NAN;
    }
    ctx.all_reduce_sum(data);
    settle_after(local, data[0], what)
}

/// [`settled_sum`] over an array in LOGICAL (row-major) element order,
/// whatever its layout, as [`ParallelContext::all_reduce_sum_array`] (whose
/// copy rule it shares). The outcome rides in the array's first logical
/// element.
pub fn settled_sum_array<S, D>(
    ctx: &ParallelContext,
    local: Result<(), FerricError>,
    a: &mut ndarray::ArrayBase<S, D>,
    what: &str,
) -> Result<(), FerricError>
where
    S: ndarray::DataMut<Elem = f64>,
    D: ndarray::Dimension,
{
    let local = with_fault(local, what);
    if !ctx.reduces() {
        return local;
    }
    let Some(first) = a.first_mut() else {
        return agree_ok(ctx, local, what);
    };
    if local.is_err() {
        *first = f64::NAN;
    }
    ctx.all_reduce_sum_array(a);
    let head = *a.first().expect("non-empty above");
    settle_after(local, head, what)
}

/// [`settled_sum_array`] over `ctx` when there is one, else `local` (with
/// the fault site): the form for a builder whose context is optional.
pub fn settled_sum_array_on<S, D>(
    ctx: Option<&ParallelContext>,
    local: Result<(), FerricError>,
    a: &mut ndarray::ArrayBase<S, D>,
    what: &str,
) -> Result<(), FerricError>
where
    S: ndarray::DataMut<Elem = f64>,
    D: ndarray::Dimension,
{
    match ctx {
        Some(c) => settled_sum_array(c, local, a, what),
        None => with_fault(local, what),
    }
}

/// The verdict of a settled reduction whose first reduced element is `head`.
fn settle_after(local: Result<(), FerricError>, head: f64, what: &str) -> Result<(), FerricError> {
    match local {
        Err(e) => Err(e),
        Ok(()) if head.is_nan() => Err(FerricError::General(format!(
            "{what}: another rank failed before this reduction (its error is in its own \
             output), or the reduced values are NaN"
        ))),
        Ok(()) => Ok(()),
    }
}

/// One stage-tagged vote ([`tagged_counts`]) of `ok` at `stage`: whether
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
/// thread-local read of an (unarmed: empty) list, nothing else.
pub fn fault_point(site: &str) -> Result<(), FerricError> {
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
        assert!(one.all_true(true, "x"));
        assert!(!one.all_true(false, "x"));
        assert_eq!(try_tagged_counts(&one, [false, true], "x").unwrap(), [0, 1]);
        assert!(!one.try_all_true(false, "x").unwrap());
    }

    #[test]
    fn one_rank_settled_sums_leave_the_data_and_return_the_outcome() {
        let one = ParallelContext::for_rank(0, 1);
        let mut v = [1.5, 2.0];
        assert!(settled_sum(&one, Ok(()), &mut v, "x").is_ok());
        assert_eq!(v, [1.5, 2.0]);
        let e = FerricError::General("local".into());
        assert!(settled_sum(&one, Err(e), &mut v, "x").is_err());
        assert_eq!(v, [1.5, 2.0], "nothing to reduce: not poisoned either");
        let mut m = ndarray::Array2::<f64>::eye(2);
        assert!(settled_sum_array(&one, Ok(()), &mut m, "x").is_ok());
        assert_eq!(m, ndarray::Array2::<f64>::eye(2));
        let bad = Err(FerricError::General("p".into()));
        assert!(settled_sum_array(&one, bad, &mut m, "x").is_err());
        let mut z = ndarray::Array1::<f64>::zeros(0);
        assert!(settled_sum_array(&one, Ok(()), &mut z, "x").is_ok());
        assert!(settled_sum_array_on(None, Ok(()), &mut z, "x").is_ok());
    }

    #[test]
    fn a_nan_head_fails_a_healthy_rank_and_keeps_its_own_error_first() {
        assert!(settle_after(Ok(()), 1.0, "x").is_ok());
        let e = settle_after(Ok(()), f64::NAN, "stage").unwrap_err();
        assert!(e.to_string().contains("stage: another rank failed"));
        let own = settle_after(Err(FerricError::General("mine".into())), f64::NAN, "s");
        assert!(own.unwrap_err().to_string().contains("mine"));
    }

    #[test]
    fn an_armed_fault_point_fails_until_its_guard_drops() {
        assert!(fault_point("site").is_ok());
        let g = inject_fault_for_test("site");
        assert!(fault_point("site").is_err());
        assert!(fault_point("other").is_ok());
        let one = ParallelContext::for_rank(0, 1);
        assert!(agree_ok(&one, Ok(()), "site").is_err());
        assert!(settled_sum(&one, Ok(()), &mut [0.0], "site").is_err());
        assert!(agree_on(None, Ok(()), "site").is_err());
        drop(g);
        assert!(fault_point("site").is_ok());
    }
}
