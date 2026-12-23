//! Configurable SCF convergence ladder: walk a sequence of RhfConfig "rungs",
//! carrying each rung's final density into the next, aborting a stuck rung early.

use crate::basis2::GuessBasisReport;
use crate::df_guess_cost::PreStagePolicy;
use crate::options::AuxBasis;
use crate::result::{ScfExit, ScfResult};
use crate::rhf::{solve_rhf, RhfConfig};
use crate::screening::SchwarzBounds;
use ferric_core::error::FerricError;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;

/// One rung of an SCF convergence ladder.
#[derive(Debug, Clone)]
pub struct Rung {
    /// Partial RHF config for this rung.
    pub config: RhfConfig,
    /// false: inherit the previous rung's final density (default, progressive
    /// refinement). true: discard incoming density and use this rung's own guess.
    pub restart: bool,
}

/// What one finished rung of a ladder did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RungOutcome {
    /// SCF iterations the rung ran, against the rung's own `max_iter`.
    pub iters: usize,
    /// The rung's exit reason.
    pub exit: ScfExit,
    /// Always `f64::NAN`: the ladder driver does not fill it in.
    pub final_err_max: f64, // best-effort; set to f64::NAN if not surfaced
    /// The rung's final total energy (Hartree).
    pub final_energy: f64,
}

/// Result of running a multi-rung SCF convergence ladder.
#[derive(Debug, Clone)]
#[must_use]
pub struct LadderResult {
    /// The first converged rung's result; if none converged, the
    /// lowest-energy rung's result.
    pub result: ScfResult,
    /// Whether some rung converged.
    pub converged: bool,
    /// Index of the converged rung. When none converged, the index of the
    /// lowest-energy rung.
    pub rung_reached: usize,
    /// One entry per rung that ran, in order.
    pub rung_outcomes: Vec<RungOutcome>,
}

/// Emit one `ladder_rung` record for a finished rung, if a JSON run log is
/// installed. No-op otherwise.
///
/// `max_iter` comes from the rung's OWN config, not from the caller's, because
/// the ladder builders HARDCODE a per-rung cap (60/60/60/80/100 -- see
/// [`default_ladder_from`] and [`ksdft_ladder`]) that overrides whatever the
/// user configured. Recording the cap next to the iteration count that hit it
/// is the point: reading a reported "iterations = 100" as a whole-run total
/// rather than as rung 4 exhausting its own budget has already produced a
/// wrong diagnosis.
fn log_rung(ctx: &ParallelContext, i: usize, cfg: &RhfConfig, r: &ScfResult) {
    if !ctx.is_root() {
        return;
    }
    let Some(rl) = crate::runlog::log() else {
        return;
    };
    let tricks = crate::runlog::rung_tricks(cfg);
    rl.ladder_rung(
        i,
        &tricks,
        cfg.max_iter,
        r.iterations,
        &format!("{:?}", r.exit),
        r.energy,
        r.converged,
    );
}

/// Remember the most recent secondary-basis report a rung produced. Only a
/// rung that started without a carried density runs the secondary SCF (rung
/// 0, or a `restart` rung); later rungs start from the carried density.
fn note_guess_report(slot: &mut Option<GuessBasisReport>, r: &ScfResult) {
    if let Some(g) = r.guess_basis.as_ref() {
        *slot = Some(g.clone());
    }
}

/// The ladder's final result with the secondary-basis report attached when a
/// rung ran the secondary SCF but the returned rung did not.
fn with_guess_report(r: ScfResult, g: &Option<GuessBasisReport>) -> ScfResult {
    crate::basis2::carry_report(r, g.clone())
}

/// Walk the ladder: run each rung, carry density forward unless `restart`, stop
/// at the first converged rung; else return the best-effort (lowest-energy)
/// non-converged result.
pub fn solve_rhf_ladder(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    ladder: &[Rung],
) -> Result<LadderResult, FerricError> {
    if ladder.is_empty() {
        return Err(FerricError::General("empty SCF ladder".into()));
    }
    let mut carried: Option<ndarray::Array2<f64>> = None;
    let mut outcomes = Vec::with_capacity(ladder.len());
    let mut best: Option<ScfResult> = None;
    let mut best_rung = 0usize;
    let mut guess_report: Option<GuessBasisReport> = None;

    for (i, rung) in ladder.iter().enumerate() {
        let mut cfg = rung.config.clone();
        if !rung.restart {
            if let Some(d) = carried.as_ref() {
                cfg.init_guess_density = Some(d.clone());
            }
        }
        eprintln!(
            "[scf-ladder] rung {i}/{}: {} (max_iter {})",
            ladder.len() - 1,
            rung_tricks(&cfg),
            cfg.max_iter
        );
        // Tag every `scf_iter` record this rung emits with the rung index, so
        // a laddered run's iteration stream is attributable. The guard
        // restores the previous tag on drop and is a single relaxed atomic
        // store whether or not a log is installed.
        let r = {
            let _rung_scope = crate::runlog::RungScope::enter(i);
            solve_rhf(ctx, mol, prep, op, bounds, &cfg)?
        };
        log_rung(ctx, i, &cfg, &r);
        // Log the OUTCOME, not just the attempt: iterations against this
        // rung's own cap (they are per-rung, NOT a total -- a recurring
        // source of confusion), the exit reason, and the energy.
        eprintln!(
            "[scf-ladder] rung {i} -> {:?} after {}/{} iters, E = {:.10}{}",
            r.exit,
            r.iterations,
            cfg.max_iter,
            r.energy,
            if r.converged { "  CONVERGED" } else { "" }
        );
        outcomes.push(RungOutcome {
            iters: r.iterations,
            exit: r.exit,
            final_err_max: f64::NAN,
            final_energy: r.energy,
        });
        note_guess_report(&mut guess_report, &r);
        if r.converged {
            return Ok(LadderResult {
                result: with_guess_report(r, &guess_report),
                converged: true,
                rung_reached: i,
                rung_outcomes: outcomes,
            });
        }
        // Carry this rung's density forward.
        carried = Some(r.density_total.clone());
        // Track best-effort (lowest energy) fallback.
        if best.as_ref().map_or(true, |b| r.energy < b.energy) {
            best = Some(r);
            best_rung = i;
        }
    }

    let result = with_guess_report(
        best.expect("non-empty ladder always sets best"),
        &guess_report,
    );
    eprintln!(
        "[scf-ladder] EXHAUSTED all {} rungs without convergence; returning the \
         lowest-energy attempt (rung {best_rung}, E = {:.10}). Every rung's \
         iteration count above is against ITS OWN cap, not a shared budget -- \
         raising `max_iter` does not extend the ladder, it resizes each rung.",
        ladder.len(),
        result.energy
    );
    Ok(LadderResult {
        result,
        converged: false,
        rung_reached: best_rung,
        rung_outcomes: outcomes,
    })
}

/// [`solve_rhf_ladder`] over [`ksdft_ladder`]`(cfg)` with the Coulomb
/// operator, returned with the config of the rung the result comes from
/// (`rung_reached`). A certificate of that result must be built from this
/// config, not from `cfg`: the later rungs add a level shift and smearing.
pub fn solve_ksdft_ladder(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    cfg: &RhfConfig,
) -> Result<(LadderResult, RhfConfig), FerricError> {
    let ladder = ksdft_ladder(cfg);
    let lr = solve_rhf_ladder(ctx, mol, prep, Operator::coulomb(), bounds, &ladder)?;
    let reached = ladder
        .get(lr.rung_reached)
        .map_or_else(|| cfg.clone(), |r| r.config.clone());
    Ok((lr, reached))
}

/// The convergence tricks a rung actually turns on, as a short human-readable
/// list. Used by the ladder's progress log.
///
/// # Why this exists
///
/// Until 2026-09-18 the ladder logged NOTHING. A hard case reported only
/// `best rung 4, exit MaxIter` at the end, which does not say which
/// accelerators were tried, whether each one helped, or why the loop gave up.
/// Diagnosing a non-converging job meant re-running under
/// `FERRIC_SCF_TRACE=1` and reading per-iteration output -- if you still had
/// the input. Naming the tricks per rung turns an opaque failure into a
/// record of what was attempted.
pub fn rung_tricks(c: &RhfConfig) -> String {
    let mut v: Vec<String> = Vec::new();
    v.push(match c.diis_flavor {
        crate::diis::DiisFlavor::Pulay => "DIIS(Pulay)".to_string(),
        crate::diis::DiisFlavor::Adiis => "ADIIS->DIIS".to_string(),
        crate::diis::DiisFlavor::Ediis => "EDIIS->DIIS".to_string(),
    });
    if c.level_shift != 0.0 {
        v.push(format!("level-shift {:.2}", c.level_shift));
    }
    if c.newton_trigger > 0.0 {
        v.push(format!("SOSCF@{:.0e}", c.newton_trigger));
    }
    if let Some(s) = c.smearing_sigma {
        v.push(format!("smearing s={s:.3}"));
    }
    if c.mom_after_iter > 0 {
        v.push(format!("MOM@{}", c.mom_after_iter));
    }
    if c.mom_reference == crate::mom::MomReference::Initial {
        v.push("MOM@start".into());
    }
    if c.use_sad_guess {
        v.push("MINAO guess".into());
    } else {
        v.push("hcore guess".into());
    }
    v.join(" + ")
}

/// Default auxiliary basis for the DF-guess pre-stage: a JK-fit set (NOT an
/// MP2/RI-fit set — see `RhfConfig::df_k_aux`'s doc on why K needs a
/// dedicated JKFIT-type basis). Kept as its own constant, distinct from
/// whatever `[mp2] auxbasis` the caller may have configured for a downstream
/// correlated method, per the project convention that SCF JK aux stays
/// separate from RPA/MP2 aux (see `ferric-jk-aux-convention`).
pub const DF_GUESS_DEFAULT_AUX: &str = crate::options::DEFAULT_JK_AUX;

/// Outcome of a run behind the DF-guess pre-stage: the exact stage's result
/// `T` plus enough of the DF stage's own outcome to audit that it actually ran
/// (iteration count, convergence, energy) without re-exposing a whole second
/// `ScfResult`. `T` is the [`ScfResult`] of [`solve_rhf_with_df_guess`]
/// ([`DfGuessResult`]) or the [`LadderResult`] of
/// [`solve_rhf_ladder_with_df_guess`].
#[derive(Debug, Clone)]
#[must_use]
pub struct DfGuessed<T> {
    /// The exact-integral stage's result. This is what callers should treat
    /// as "the" SCF result — the DF stage is purely a density generator and
    /// never contributes to the returned energy/orbitals.
    pub result: T,
    /// Iteration count of the DF (fitted J/K) pre-stage.
    pub df_iterations: usize,
    /// Whether the DF pre-stage satisfied its own (loose) convergence gate.
    /// `false` is not fatal here — even a partially-converged DF density is a
    /// far better starting point than hcore/MINAO for the exact stage, so a
    /// non-convergent DF stage is not an error, only a (silent, by design —
    /// see `solve_rhf_with_df_guess` doc) missed speedup.
    pub df_converged: bool,
    /// The DF pre-stage's own final energy (fitted, NOT physically meaningful
    /// as a final answer — reported for diagnostics/logging only). NaN when the
    /// pre-stage did not run (see `fallback`).
    pub df_energy: f64,
    /// `Some(reason)` when the pre-stage ran out of memory and the exact stage
    /// started from its own guess instead. It may have failed mid-iteration, so
    /// `df_iterations` = 0 means "no pre-stage density was used", not "no DF work".
    pub fallback: Option<String>,
    /// `true` when the pre-stage did not run: the SCF itself fits J and K on
    /// the pre-stage's auxiliary basis ([`df_guess_repeats_the_scf`]), or a
    /// defaulted pre-stage was estimated not to pay
    /// ([`crate::df_guess_cost`]). `result` is then the SCF from its own
    /// guess, and `df_iterations` is 0. [`skip_reason`](Self::skip_reason)
    /// says which.
    pub skipped: bool,
    /// Why the pre-stage was skipped (`None` when it was not).
    pub skip_reason: Option<String>,
}

/// [`solve_rhf_with_df_guess`]'s outcome: the exact stage's `ScfResult`.
pub type DfGuessResult = DfGuessed<ScfResult>;

impl<T> DfGuessed<T> {
    /// The result of a run whose pre-stage was skipped
    /// ([`df_guess_repeats_the_scf`]): `result` is the SCF itself.
    fn pre_stage_skipped(result: T, reason: String) -> Self {
        Self {
            result,
            df_iterations: 0,
            df_converged: false,
            df_energy: f64::NAN,
            fallback: None,
            skipped: true,
            skip_reason: Some(reason),
        }
    }

    /// The exact stage's result, and the pre-stage's outcome with no result
    /// of its own.
    pub fn split(self) -> (T, DfGuessed<()>) {
        let DfGuessed {
            result,
            df_iterations,
            df_converged,
            df_energy,
            fallback,
            skipped,
            skip_reason,
        } = self;
        let pre = DfGuessed {
            result: (),
            df_iterations,
            df_converged,
            df_energy,
            fallback,
            skipped,
            skip_reason,
        };
        (result, pre)
    }
}

/// `max_iter` cap for the DF pre-stage (see `solve_rhf_with_df_guess` doc,
/// "Loose DF-stage threshold" section): 25 is generous relative to Psi4's own
/// ~10-ish DF pre-iterations, while still much less than a typical exact-SCF
/// `max_iter` budget (default 200) — this stage exists to get INTO the right
/// basin cheaply, not to fully converge there.
pub const DF_GUESS_MAX_ITER: usize = 25;

/// `max_iter` for the DF pre-stage when `FERRIC_DF_GUESS_TIGHT` is on.
///
/// MEASURED (benzene/aug-cc-pVDZ), and the measurement CORRECTED an assumption:
///
/// | tight cap | DF iters | exact iters | USER  |
/// |-----------|----------|-------------|-------|
/// | 25        | 25 (stalled) | 6       | 122.82 s |
/// | 120       | 100 (stalled) | 6      | 136.90 s |
///
/// Raising the cap bought ZERO exact iterations and cost 75 extra DF ones. The
/// binding constraint was never the cap: the DF stage simply CANNOT reach the
/// exact stage's thresholds, because the RI-fitted Fock has a different fixed
/// point (~1e-4 Ha away) — which is exactly what `DF_GUESS_DENSITY_CONV_LOOSEN`
/// was built around in the first place. The "a DF iteration costs ~1% of an
/// exact one, so spend 100 of them to save one exact" argument is sound
/// economics but rests on the DF density continuing to IMPROVE; past the stall
/// point it does not, so the extra iterations are pure cost.
///
/// Kept at the loose policy's cap: past ~25 the DF stage is spinning at its own
/// fixed point, not converging toward the exact one.
pub const DF_GUESS_TIGHT_MAX_ITER: usize = DF_GUESS_MAX_ITER;

/// Loosening factor applied to `density_conv` for the DF pre-stage (see
/// `solve_rhf_with_df_guess` doc).
const DF_GUESS_DENSITY_CONV_LOOSEN: f64 = 1e3;
/// Floor on the DF pre-stage's `density_conv`, so a caller with an already
/// loose target doesn't get an even-looser DF stage than that floor implies.
const DF_GUESS_DENSITY_CONV_FLOOR: f64 = 1e-5;
/// Loosening factor applied to `energy_conv` for the DF pre-stage.
const DF_GUESS_ENERGY_CONV_LOOSEN: f64 = 10.0;
/// Floor on the DF pre-stage's `energy_conv`.
const DF_GUESS_ENERGY_CONV_FLOOR: f64 = 1e-2;

/// Two-stage "DF guess" SCF: converge a density-fitted J/K SCF to a LOOSE
/// threshold first, then hand its converged (or best-effort) density to a
/// fresh exact-4-index-integral SCF that runs to the caller's real
/// `energy_conv`/`density_conv`. Mirrors Psi4's "Andy trick 2.0"
/// (`psi4/driver/procrouting/scf_proc/scf_iterator.py:56-100`,
/// `scf_compute_energy`): DF pre-iterations are far cheaper per-iteration
/// than exact 4-index ones, and the fitted Fock operator's basin is close
/// enough to the exact one that most of the iteration budget can be spent
/// there instead.
///
/// `df_aux` selects the J/K fitting basis for the pre-stage only (`None` ->
/// [`DF_GUESS_DEFAULT_AUX`]); it is never applied to the exact stage. `base`
/// is the exact-stage config (its own `df_j_aux`/`df_k_aux` — normally both
/// `None` — are left untouched and used verbatim for the exact stage).
///
/// # Why this is safe to bolt on as a pure wrapper
///
/// `base` is passed through UNCHANGED as the exact stage's config except for
/// `init_guess_density` (set to the DF stage's final density) and
/// `use_sad_guess` (forced `false`, since we now have a real starting
/// density and must not let the MINAO/SAD guess override it — see
/// `solve_rhf`'s guess-precedence doc: `init_guess_density` already wins over
/// `use_sad_guess`, but setting it `false` here makes the precedence
/// explicit rather than incidental). Every other field — `df_j_aux`/
/// `df_k_aux` on `base` in particular — is whatever the CALLER wants for the
/// exact stage (normally `None`, i.e. actually exact); the DF stage builds
/// its OWN separate config with its own aux and never mutates `base`.
///
/// # DIIS reset at the DF→exact handoff
///
/// Psi4 explicitly resets its DIIS subspace at the handoff
/// (`diis_manager_.reset_subspace()`) because the DF stage's error vectors
/// are computed from a *different* (fitted) Fock operator and would poison
/// the exact stage's extrapolation. Ferric needs no equivalent call here:
/// `solve_rhf` constructs a brand-new `DiisDriver` from scratch on every
/// invocation (see the top of its iteration setup) — there is no DIIS state
/// that persists across separate `solve_rhf` calls in the first place. Two
/// independent `solve_rhf` calls (as used here, and as `solve_rhf_ladder`
/// already relies on for its rung-to-rung transitions) are DIIS-isolated by
/// construction; only the density crosses the boundary. So the "reset" Psi4
/// needs is already the default ferric behavior — there is nothing extra to
/// wire up.
///
/// # Loose DF-stage threshold
///
/// The DF stage's fitted Fock operator has a DIFFERENT fixed point than the
/// exact one (the RI approximation shifts it, typically ~1e-4 Ha territory
/// per `default_ladder_from`'s doc on the historical DF-JK-ladder removal).
/// Converging the DF stage to the caller's real (possibly 1e-8-1e-10) density
/// threshold would burn iterations chasing precision in a density that the
/// exact stage is about to perturb anyway. We instead loosen BOTH gates by a
/// fixed factor relative to whatever the caller asked the exact stage to hit:
///   - `density_conv`: `max(base.density_conv * 1e3, 1e-5)` — three orders
///     looser than the target, floored at 1e-5 so a caller who already asked
///     for something loose (e.g. 1e-4) doesn't get a DF stage LOOSER than
///     that ratio would suggest is still a meaningful gate.
///   - `energy_conv`: `max(base.energy_conv * 10.0, 1e-2)` — one order looser
///     than the exact stage's (already loose, 1e-3-default) sanity bound.
/// `max_iter` is capped at [`DF_GUESS_MAX_ITER`]. If the DF stage hits
/// `max_iter` without converging, its (still much-improved-over-cold-guess)
/// density is used anyway — see `DfGuessResult::df_converged`.
///
/// # A fitted SCF skips the pre-stage
///
/// When `base` itself fits J and K on the pre-stage's aux basis, the
/// pre-stage would repeat the SCF; it is skipped and the result is
/// `solve_rhf(base)`, flagged `skipped` (see [`df_guess_repeats_the_scf`]).
///
/// # Out of memory
///
/// The pre-stage only ever chooses a starting density, so a run must not die for
/// want of memory for it: on [`FerricError::MemoryExhausted`] this warns and runs
/// the exact stage from the guess `base` would otherwise use. Any other pre-stage
/// error propagates, and so does any error from the exact stage itself. Under
/// MPI memory failure stays a hard error too: one rank falling back while the
/// others sit in DF collectives would hang the job.
pub fn solve_rhf_with_df_guess(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    base: &RhfConfig,
    df_aux: Option<&str>,
) -> Result<DfGuessResult, FerricError> {
    let stage = DfPreStage {
        base,
        df_aux,
        start: None,
    };
    with_df_pre_stage(ctx, mol, prep, op, bounds, stage, |seed| {
        let exact_cfg = seed.map_or_else(|| base.clone(), |df| seeded_from_df(base, df));
        let result = solve_rhf(ctx, mol, prep, op, bounds, &exact_cfg)?;
        // The secondary-basis guess (if any) ran inside the DF pre-stage; the
        // exact stage starts from the DF density, so carry the report forward.
        Ok(match seed {
            Some(df) => crate::basis2::carry_report(result, df.guess_basis.clone()),
            None => result,
        })
    })
}

/// [`solve_rhf_ladder`] behind the DF-guess pre-stage: the pre-stage runs on
/// rung 0's config (the same pre-stage [`solve_rhf_with_df_guess`] runs), and
/// rung 0 starts from its density; later rungs carry density forward as
/// [`solve_rhf_ladder`] always does. Every rung is otherwise unchanged, so the
/// ladder's escalation is what it is without the pre-stage.
///
/// The out-of-memory fallback and the fitted-SCF skip are those of
/// [`solve_rhf_with_df_guess`]. An empty ladder is the same error as in
/// [`solve_rhf_ladder`].
pub fn solve_rhf_ladder_with_df_guess(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    ladder: &[Rung],
    df_aux: Option<&str>,
) -> Result<DfGuessed<LadderResult>, FerricError> {
    let Some(rung0) = ladder.first() else {
        return Err(FerricError::General("empty SCF ladder".into()));
    };
    let stage = DfPreStage {
        base: &rung0.config,
        df_aux,
        start: None,
    };
    with_df_pre_stage(ctx, mol, prep, op, bounds, stage, |seed| {
        let Some(df) = seed else {
            return solve_rhf_ladder(ctx, mol, prep, op, bounds, ladder);
        };
        let mut seeded = ladder.to_vec();
        seeded[0].config = seeded_from_df(&rung0.config, df);
        let mut lr = solve_rhf_ladder(ctx, mol, prep, op, bounds, &seeded)?;
        lr.result = crate::basis2::carry_report(lr.result, df.guess_basis.clone());
        Ok(lr)
    })
}

/// [`solve_rhf_with_df_guess`] whose fitted pre-stage starts from `start`
/// (a closed-shell AO density) instead of the MINAO guess: what a geometry
/// driver runs at a warm-started geometry
/// ([`crate::warm_start::solve_rhf_warm`]), so the carried orbitals seed the
/// cheap fitted iterations and the exact stage starts from the fitted fixed
/// point. `base` must carry no starting density of its own (it is the cold
/// config; [`df_guess_blocker`] decides on it). The exact stage, the
/// fitted-SCF skip and the out-of-memory fallback are
/// [`solve_rhf_with_df_guess`]'s, except that both fall back to `start`.
/// The pre-stage fits on its default auxiliary basis
/// ([`DF_GUESS_DEFAULT_AUX`]), as a geometry driver's does.
///
/// MEASURED 2026-12-05 (n-dodecane/cc-pVDZ RHF, four warm optimizer
/// geometries): 6-7 exact builds from the carried orbitals alone, 4 after a
/// 6-7 iteration (~2 s) fitted stage started from them; SCF 23.6-28.4 s ->
/// 17.3-18.1 s per geometry.
pub fn solve_rhf_with_df_guess_from(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    base: &RhfConfig,
    start: &ndarray::Array2<f64>,
) -> Result<DfGuessResult, FerricError> {
    let mut from_start = base.clone();
    from_start.init_guess_density = Some(start.clone());
    let stage = DfPreStage {
        base,
        df_aux: None,
        start: Some(start),
    };
    with_df_pre_stage(ctx, mol, prep, op, bounds, stage, |seed| {
        let exact_cfg = seed.map_or_else(|| from_start.clone(), |df| seeded_from_df(base, df));
        let result = solve_rhf(ctx, mol, prep, op, bounds, &exact_cfg)?;
        Ok(match seed {
            Some(df) => crate::basis2::carry_report(result, df.guess_basis.clone()),
            None => result,
        })
    })
}

/// `base` started from the DF pre-stage's density. `init_guess_density`
/// already outranks `use_sad_guess` in `solve_rhf`; clearing the latter makes
/// the precedence explicit.
fn seeded_from_df(base: &RhfConfig, df: &ScfResult) -> RhfConfig {
    let mut exact_cfg = base.clone();
    exact_cfg.init_guess_density = Some(df.density_total.clone());
    exact_cfg.use_sad_guess = false;
    exact_cfg
}

/// What the DF-guess pre-stage of [`with_df_pre_stage`] runs: the cold
/// config `base`, the auxiliary basis `df_aux` (`None`:
/// [`DF_GUESS_DEFAULT_AUX`]) and the starting density `start` (`None`: its
/// own MINAO guess).
#[derive(Clone, Copy)]
struct DfPreStage<'a> {
    base: &'a RhfConfig,
    df_aux: Option<&'a str>,
    start: Option<&'a ndarray::Array2<f64>>,
}

/// The one driver behind [`solve_rhf_with_df_guess`] and
/// [`solve_rhf_ladder_with_df_guess`]: skip the pre-stage when it would repeat
/// the SCF ([`df_guess_repeats_the_scf`]), else run it and call `exact` with
/// its result; on [`FerricError::MemoryExhausted`] (single rank) warn, log and
/// call `exact(None)`, which starts from `base`'s own guess.
fn with_df_pre_stage<T>(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    stage: DfPreStage<'_>,
    exact: impl FnOnce(Option<&ScfResult>) -> Result<T, FerricError>,
) -> Result<DfGuessed<T>, FerricError> {
    let DfPreStage {
        base,
        df_aux,
        start,
    } = stage;
    let aux = df_aux.unwrap_or(DF_GUESS_DEFAULT_AUX);
    let tight = match pre_stage_policy(mol, prep, bounds, base, df_aux) {
        PreStagePolicy::Skip(why) => {
            return exact(None).map(|r| DfGuessed::pre_stage_skipped(r, why))
        }
        p => p == PreStagePolicy::Tight,
    };
    let t = ferric_core::timing::Stage::start("scf:df-pre-stage");
    let pre_stage = match start {
        _ if PRE_STAGE_REFUSED.with(std::cell::Cell::get) => Err(FerricError::MemoryExhausted(
            "memory pool exhausted: the DF-guess pre-stage was refused by \
             `with_df_pre_stage_refused` (a test seam)"
                .into(),
        )),
        _ => df_pre_stage_config(base, aux, tight).and_then(|mut df_cfg| {
            df_cfg.init_guess_density = start.cloned();
            ferric_core::memory::choices::in_stage("df-guess", || {
                solve_rhf(ctx, mol, prep, op, bounds, &df_cfg)
            })
        }),
    };
    t.end();
    match pre_stage {
        Ok(df) => Ok(DfGuessed {
            result: exact(Some(&df))?,
            df_iterations: df.iterations,
            df_converged: df.converged,
            df_energy: df.energy,
            fallback: None,
            skipped: false,
            skip_reason: None,
        }),
        Err(FerricError::MemoryExhausted(reason)) if ctx.size <= 1 => {
            warn_df_guess_fallback(base, start.is_some(), &reason);
            Ok(DfGuessed {
                result: exact(None)?,
                df_iterations: 0,
                df_converged: false,
                df_energy: f64::NAN,
                fallback: Some(reason),
                skipped: false,
                skip_reason: None,
            })
        }
        Err(e) => Err(e),
    }
}

thread_local! {
    /// [`with_df_pre_stage_refused`]'s switch on this thread.
    static PRE_STAGE_REFUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with every DF-guess pre-stage started on THIS thread refused as
/// out of memory before it builds anything, so the fallback arm of
/// [`solve_rhf_with_df_guess`] (and its siblings) runs. A test seam, not
/// part of the API.
///
/// Why a seam and not a pool: the pre-stage's fitted tensors are admitted
/// against the pool's free bytes and fall back to spilled or recomputed
/// tiers whose charges are soft, so no pool size found makes it fall back.
/// MEASURED 2026-12-06 (water/cc-pVDZ, pools of 1/64 to 24/64 of the DF
/// tensor, `tests/df_guess_memory.rs`): the guess-led run and the exact stage
/// alone run down to 4/64 and are both refused at 3/64 and below. The arm is
/// still reachable in production: a dressed tensor the pool refuses whose
/// spill the disk also refuses is `MemoryExhausted`. Restored when `f`
/// returns or unwinds.
#[doc(hidden)]
pub fn with_df_pre_stage_refused<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PRE_STAGE_REFUSED.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(PRE_STAGE_REFUSED.with(|c| c.replace(true)));
    f()
}

/// Whether `base` already fits both J and K on the pre-stage's auxiliary
/// basis (`df_aux`, default [`DF_GUESS_DEFAULT_AUX`]).
///
/// The pre-stage is `base` with that aux and an iteration cap, so for such a
/// `base` it would solve the same fitted SCF, and the stage after it would
/// rebuild the same fitters to confirm the same fixed point. Skipping it
/// returns `solve_rhf(base)` itself: the same fixed point, reached from
/// `base`'s own guess, so the result agrees with the two-stage one within the
/// SCF convergence thresholds rather than bitwise. The other choice, handing
/// the pre-stage's fitters to the second stage, would keep the bits but still
/// pay for the confirming iterations, and would carry built fitters across
/// `solve_rhf` calls, where nothing ties them to the geometry they were built
/// for.
///
/// The bases compare by content, so an alias spelling of the same set counts.
pub fn df_guess_repeats_the_scf(base: &RhfConfig, df_aux: Option<&str>) -> bool {
    let Ok(AuxBasis::Fit(pre_stage_aux)) = AuxBasis::parse(df_aux.unwrap_or(DF_GUESS_DEFAULT_AUX))
    else {
        return false;
    };
    let fitted_on_pre_stage_aux =
        |aux: &Option<AuxBasis>| aux.as_ref().and_then(AuxBasis::fit) == Some(&pre_stage_aux);
    fitted_on_pre_stage_aux(&base.df_j_aux) && fitted_on_pre_stage_aux(&base.df_k_aux)
}

/// Warn and log that the DF pre-stage ran out of memory and the exact stage
/// starts from the guess `base` would otherwise use.
fn warn_df_guess_fallback(base: &RhfConfig, seeded: bool, reason: &str) {
    let guess = if seeded || base.init_guess_density.is_some() {
        "the supplied density"
    } else if base.guess_basis.is_some() {
        "the secondary-basis guess"
    } else if base.use_sad_guess {
        "the MINAO guess"
    } else {
        "the hcore guess"
    };
    eprintln!(
        "[ferric] WARNING: DF-guess pre-stage ran out of memory and its density is unused; \
         starting the SCF from {guess}. It may take more iterations, and an SCF with several \
         solutions may reach a different one.\n{reason}"
    );
    if let Some(rl) = crate::runlog::log() {
        rl.note(
            "df_guess_fallback",
            serde_json::json!({ "reason": reason, "guess": guess }),
        );
    }
}

/// The main DFT grid of a Kohn-Sham pre-stage: [`DF_GUESS_GRID`] (radial x
/// angular, the production pruning and weight cut), or the exact stage's own
/// grid `user` (`None`: the production grid) when that is no finer in
/// either direction.
///
/// The pre-stage only chooses a starting density, and its XC cost is paid on
/// every fitted iteration plus one grid build. MEASURED 2026-12-19
/// (PBE0/def2-SVP water chains on a flat 75x302 grid, 4 threads): the
/// pre-stage's own grid build took 1.5 s at 16 waters, 4.4 s at 24 and 27 s
/// at 48, its XC 0.39-2.0 s per iteration; on 50x110 the build is 0.22 s at
/// 16 waters and 0.68 s at 24, and the exact stage after it still converges
/// in the same 5 (tight) or 6 (loose) iterations.
pub fn pre_stage_grid(
    user: Option<&ferric_dft::grid::AtomicGridConfig>,
) -> ferric_dft::grid::AtomicGridConfig {
    let (r, a) = DF_GUESS_GRID;
    match user {
        Some(g) if g.n_radial <= r && g.n_angular <= a => g.clone(),
        _ => ferric_dft::grid::AtomicGridConfig::production_sized(r, a),
    }
}

/// `(radial, angular)` points of [`pre_stage_grid`].
pub const DF_GUESS_GRID: (usize, usize) = (50, 110);

thread_local! {
    /// [`with_df_guess_requested`]'s switch on this thread.
    static PRE_STAGE_REQUESTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with every DF-guess pre-stage started on THIS thread treated as
/// explicitly requested (`df_guess = true`) when `requested` holds: the cost
/// estimate still picks its stopping point but never skips it. Restored when
/// `f` returns or unwinds.
pub fn with_df_guess_requested<R>(requested: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PRE_STAGE_REQUESTED.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(PRE_STAGE_REQUESTED.with(|c| c.replace(requested)));
    f()
}

/// How the pre-stage on `df_aux` (`None`: [`DF_GUESS_DEFAULT_AUX`]) runs
/// for `base` on `mol`: skipped where it would repeat the SCF
/// ([`df_guess_repeats_the_scf`]) or where a fitted iteration is estimated
/// to cost about as much as an exact one ([`crate::df_guess_cost`]), unless
/// explicitly requested ([`with_df_guess_requested`]), where it runs loose
/// instead. The cost decision and its numbers are noted in the run log
/// (`df_guess_cost` record). The record leaves the request out: a full
/// input that spells `df_guess = true` and a minimal one that leaves it
/// unset log the same run wherever the estimate does not skip
/// (`ferric-cli/tests/full_examples_anchor.rs`).
fn pre_stage_policy(
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    base: &RhfConfig,
    df_aux: Option<&str>,
) -> PreStagePolicy {
    if df_guess_repeats_the_scf(base, df_aux) {
        return PreStagePolicy::Skip("the SCF already fits J and K on the pre-stage aux".into());
    }
    let aux = df_aux.unwrap_or(DF_GUESS_DEFAULT_AUX);
    let Some(naux) = crate::df_guess_cost::aux_function_count(mol, aux) else {
        // `df_pre_stage_config` reports an aux that does not load.
        return PreStagePolicy::Tight;
    };
    let nocc = usize::try_from(mol.nelec() / 2).unwrap_or(0);
    let cost = crate::df_guess_cost::estimate(prep, bounds, nocc, naux, base.integral_thresh);
    let requested = PRE_STAGE_REQUESTED.with(std::cell::Cell::get);
    let policy = as_requested(cost.policy(), requested);
    if let Some(rl) = crate::runlog::log() {
        rl.note(
            "df_guess_cost",
            serde_json::json!({
                "exact_work": cost.exact_work,
                "fitted_work": cost.fitted_work,
                "ratio": cost.ratio(),
                "policy": match &policy {
                    PreStagePolicy::Tight => "tight",
                    PreStagePolicy::Loose => "loose",
                    PreStagePolicy::Skip(_) => "skip",
                },
            }),
        );
    }
    if ferric_core::timing::enabled() {
        eprintln!(
            "[timing] df-guess-cost exact_work {:.4e} fitted_work {:.4e} ratio {:.4e} policy {policy:?}",
            cost.exact_work,
            cost.fitted_work,
            cost.ratio(),
        );
    }
    policy
}

/// `policy` under an explicit request: a requested pre-stage is never
/// skipped, it runs loose where the estimate would skip it.
fn as_requested(policy: PreStagePolicy, requested: bool) -> PreStagePolicy {
    match policy {
        PreStagePolicy::Skip(_) if requested => PreStagePolicy::Loose,
        p => p,
    }
}

/// `FERRIC_DF_GUESS_TIGHT`: `Some(false)` for `0`/`off`/`false`,
/// `Some(true)` for `1`/`on`/`true`, `None` when unset or anything else.
fn tight_override() -> Option<bool> {
    match std::env::var("FERRIC_DF_GUESS_TIGHT").ok()?.as_str() {
        "0" | "off" | "false" => Some(false),
        "1" | "on" | "true" => Some(true),
        _ => None,
    }
}

/// Shared DF pre-stage construction: builds the loosened DF-J/DF-K `RhfConfig`
/// (same aux/looseness convention documented on [`solve_rhf_with_df_guess`])
/// and runs it, returning the DF stage's raw `ScfResult` (fitted energy,
/// NOT physically meaningful as a final answer). Factored out so
/// [`solve_rhf_with_df_guess`] and `df_increments::solve_rhf_with_df_increments`
/// share ONE definition of "what the DF pre-stage is" instead of two configs
/// that could silently drift apart.
pub(crate) fn run_df_guess_pre_stage(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    base: &RhfConfig,
    df_aux: Option<&str>,
) -> Result<ScfResult, FerricError> {
    let df_cfg = df_pre_stage_config(base, df_aux.unwrap_or(DF_GUESS_DEFAULT_AUX), true)?;
    solve_rhf(ctx, mol, prep, op, bounds, &df_cfg)
}

/// The DF pre-stage's config from the exact stage's `base`, fitted on the
/// bundled set `aux` (an unknown name, or an opt-out spelling, is an error).
/// It carries no raw hand-off ([`crate::raw_handoff::without_handoff`]): a
/// gradient that follows the exact stage reads that stage's tensors only, so
/// the fitted pre-stage must never deposit a tensor or metric into its slot.
///
/// `tight` runs the pre-stage to its stall point (the caller's own
/// thresholds, capped at [`DF_GUESS_TIGHT_MAX_ITER`]); otherwise it stops at
/// the loosened gate. `FERRIC_DF_GUESS_TIGHT` overrides `tight` either way.
/// A Kohn-Sham pre-stage runs on [`pre_stage_grid`].
fn df_pre_stage_config(base: &RhfConfig, aux: &str, tight: bool) -> Result<RhfConfig, FerricError> {
    let fit = match AuxBasis::parse(aux)? {
        AuxBasis::Fit(fit) => fit,
        AuxBasis::Off => {
            return Err(FerricError::General(format!(
                "df_guess_aux = {aux:?} turns density fitting off; the DF-guess pre-stage needs \
                 an auxiliary basis"
            )))
        }
    };
    let mut df_cfg = crate::raw_handoff::without_handoff(base);
    df_cfg.df_j_aux = Some(AuxBasis::Fit(fit.clone()));
    df_cfg.df_k_aux = Some(AuxBasis::Fit(fit));
    // The fitted pre-stage has no in-core route; `[scf] eri` applies to the
    // exact stage after it.
    df_cfg.eri = crate::incore_jk::EriMode::Auto;
    // The fitted K replaces any pluggable exchange builder of the exact
    // stage: COSX next to a named df_k_aux is refused, and LinK is skipped
    // with a warning, so neither belongs in the pre-stage.
    df_cfg.k_builder = None;

    // MEASURED: running the DF pre-stage to its STALL POINT (rather than to a
    // loosened threshold) is a win at both bases, benzene, 4 threads, idle box:
    //
    // |           | DF iters | exact iters | wall     | USER      |
    // |-----------|----------|-------------|----------|-----------|
    // | aDZ loose |     7    |      7      |  36.73 s |  140.73 s |
    // | aDZ tight |    25    |      6      |  32.16 s |  122.82 s |  1.15x
    // | aTZ loose |     7    |      6      | 375.73 s | 1460.25 s |
    // | aTZ tight |    25    |      5      | 318.92 s | 1231.10 s |  1.18x
    //
    // Converged energies are identical (aTZ: -230.7808857506 both ways).
    //
    // What the win actually is: the DF stage does NOT converge — it hits the
    // iteration cap in every tight run. The saving comes from letting it run
    // until it stalls at the fitted Fock's own fixed point (~1e-4 Ha from the
    // exact one), which is a better starting density than the loosened gate
    // stops at, and buys one fewer EXACT iteration. A DF iteration costs ~1%
    // of an exact one (Psi4's timer.dat at aDZ: 0.2 vs 27.7 CPU-s per JK
    // call), so trading ~18 extra DF iterations for one exact build is
    // strongly positive. Past the stall point it is NOT: raising the cap to
    // 120 spent 75 more DF iterations for ZERO extra exact-iteration saving
    // (aDZ USER 122.82 -> 136.90 s).
    //
    // This lives in the SHARED helper deliberately. It was previously inlined
    // in `solve_rhf_with_df_guess`; when `df_increments` factored this helper
    // out, a cherry-pick resolved the overlap in favour of the helper and
    // would have silently reverted the policy — compiling cleanly, producing
    // correct energies, and quietly giving back the 1.18x. Both callers now
    // share one definition so they cannot drift.
    //
    // That trade holds only while a fitted iteration is far cheaper than an
    // exact one. MEASURED 2026-12-19 (PBE0/def2-SVP water chains, 4 threads,
    // pre-stage on the coarse grid): at 16 waters, where a fitted J/K build
    // is ~1/4 of an exact one, the tight run was 13.73 s and the loose one
    // 14.11 s; at 24 waters (~1/2) tight 38.16 s, loose 36.16 s. So the
    // caller picks `tight` by the cost estimate
    // ([`crate::df_guess_cost::PreStagePolicy`]).
    //
    // `FERRIC_DF_GUESS_TIGHT=0` / `=1` forces the loosened / tight policy for
    // A/B without a rebuild.
    if tight_override().unwrap_or(tight) {
        // Inherit base.density_conv / base.energy_conv verbatim; the cap still
        // stops a fitted Fock that cannot reach the exact thresholds, so this
        // degrades to "best DF density available" rather than spinning.
        df_cfg.max_iter = base.max_iter.min(DF_GUESS_TIGHT_MAX_ITER);
    } else {
        df_cfg.density_conv =
            (base.density_conv * DF_GUESS_DENSITY_CONV_LOOSEN).max(DF_GUESS_DENSITY_CONV_FLOOR);
        df_cfg.energy_conv =
            (base.energy_conv * DF_GUESS_ENERGY_CONV_LOOSEN).max(DF_GUESS_ENERGY_CONV_FLOOR);
        df_cfg.max_iter = base.max_iter.min(DF_GUESS_MAX_ITER);
    }

    if df_cfg.xc.is_some() {
        df_cfg.dft_grid = Some(pre_stage_grid(base.dft_grid.as_ref()));
    }

    // The DF stage still wants its own fast route to a starting density,
    // exactly like an un-laddered `solve_rhf` call would.
    df_cfg.init_guess_density = None;
    Ok(df_cfg)
}

/// Why there is no DF-guess pre-stage on an open shell: the reason
/// [`df_guess_blocker`] gives there and the Python open-shell entry points
/// refuse `df_guess=` with.
pub const DF_GUESS_CLOSED_SHELL: &str =
    "the DF-guess pre-stage (ladder::solve_rhf_with_df_guess) seeds the closed-shell solve only; \
     the open-shell solvers have no fitted pre-stage";

/// Why the DF-guess pre-stage does not apply to the closed-shell SCF `base`
/// on `mol`, or `None` when it does. It applies only where it can save
/// something and changes nothing else the caller asked for:
///
/// - some J or K build is four-centre (exact J, or exact HF/global-hybrid
///   exchange including LinK) or seminumerical (COSX K), so a fitted
///   iteration is cheaper than one of the SCF's own; a fully fitted SCF has
///   nothing to save. COSX counts: MEASURED 2026-12-05, n-dodecane/cc-pVDZ
///   RHF, one COSX build ~25 s against ~3 s for the whole fitted pre-stage,
///   and RIJCOSX from the MINAO guess took 13 COSX builds plus the final-grid
///   pass (past a 360 s timeout);
/// - the pre-stage aux (`df_aux`, default [`DF_GUESS_DEFAULT_AUX`]) is bundled
///   and covers every element of `mol`;
/// - no starting point of the caller's own: no `init_guess_density` (`dm0`),
///   no secondary-basis guess, no core-Hamiltonian guess, no MOM (it follows
///   the guess orbitals);
/// - point-group blocking is off (the blocked solver has no pre-stage);
/// - `mol` is a closed shell ([`DF_GUESS_CLOSED_SHELL`], checked first).
///
/// Caller-level conditions (a Python `fock_hook`) are checked by the caller,
/// which knows them. A gradient taken from the converged exact stage is not
/// one: the pre-stage moves the start, not the fixed point.
pub fn df_guess_blocker(base: &RhfConfig, mol: &Molecule, df_aux: Option<&str>) -> Option<String> {
    if mol.multiplicity > 1 {
        return Some(DF_GUESS_CLOSED_SHELL.into());
    }
    if base.symmetry {
        return Some("point-group symmetry blocking is on".into());
    }
    if base.init_guess_density.is_some() {
        return Some("a starting density (dm0) was supplied".into());
    }
    if base.guess_basis.is_some() {
        return Some("a secondary-basis guess was requested".into());
    }
    if !base.use_sad_guess {
        return Some("the core-Hamiltonian guess was requested".into());
    }
    if base.mom_enabled() {
        return Some("MOM follows the guess orbitals".into());
    }
    let exchange = crate::fock_assembly::JkExchange::from_config(base);
    let route = match crate::fock_assembly::resolve_jk_route(
        base,
        exchange,
        crate::result::Spin::Restricted,
    ) {
        Ok(r) => r,
        Err(e) => return Some(format!("the J/K route does not resolve: {e}")),
    };
    let exact_k = route.k_consumed && route.omega == 0.0 && !route.cosx_k && !route.k_df_routed;
    let cosx_k = route.k_consumed && route.cosx_k;
    if route.j_aux.is_some() && !exact_k && !cosx_k {
        return Some("no four-centre J or K build and no COSX K (J/K are density-fitted)".into());
    }
    let aux = df_aux.unwrap_or(DF_GUESS_DEFAULT_AUX);
    let aux_set = match ferric_core::basis::bundled(aux) {
        Ok(b) => b,
        Err(e) => return Some(format!("the pre-stage aux {aux:?} does not load: {e}")),
    };
    if let Some(a) = mol
        .atoms
        .iter()
        .find(|a| aux_set.for_element(a.z).is_none())
    {
        return Some(format!(
            "the pre-stage aux {aux:?} has no shells for {}",
            a.symbol
        ));
    }
    None
}

/// Whether a closed-shell SCF runs the DF-guess pre-stage, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct DfGuessPlan {
    /// Why it does not run (`None` when it does).
    pub reason: Option<String>,
    /// The caller's `df_guess` (`None` = unset). An explicit `Some(true)`
    /// runs the pre-stage even where the cost estimate would skip it
    /// ([`with_df_guess_requested`]).
    pub requested: Option<bool>,
    /// The pre-stage's aux basis.
    pub aux: String,
}

impl DfGuessPlan {
    /// The pre-stage runs: no [`reason`](Self::reason) against it.
    pub fn run(&self) -> bool {
        self.reason.is_none()
    }

    /// Run `f` (a solve behind the pre-stage) under this plan's request:
    /// inside [`with_df_guess_requested`] when `df_guess = true` was explicit.
    pub fn scope<R>(&self, f: impl FnOnce() -> R) -> R {
        with_df_guess_requested(self.requested == Some(true), f)
    }

    /// Decide for `base` on `mol`: `requested` is the caller's `df_guess`
    /// (`None` = unset, which runs the pre-stage wherever neither
    /// [`df_guess_blocker`] nor `caller_blocker` stands against it), and
    /// `caller_blocker` a condition only the caller knows (a Fock hook, a
    /// gradient task). An explicit `Some(true)` that cannot apply is an
    /// error naming the reason; unset, the pre-stage is off for that reason.
    /// The decision is noted in the run log (`df_guess` record) when one is
    /// installed.
    pub fn decide(
        requested: Option<bool>,
        base: &RhfConfig,
        mol: &Molecule,
        df_aux: Option<&str>,
        caller_blocker: Option<&str>,
    ) -> Result<Self, FerricError> {
        let aux = df_aux.unwrap_or(DF_GUESS_DEFAULT_AUX).to_string();
        let blocker = || {
            caller_blocker
                .map(str::to_string)
                .or_else(|| df_guess_blocker(base, mol, df_aux))
        };
        let reason = match requested {
            Some(false) => Some("df_guess is off".to_string()),
            Some(true) => match blocker() {
                Some(why) => {
                    return Err(FerricError::General(format!(
                        "df_guess = true does not apply here: {why}"
                    )))
                }
                None => None,
            },
            None => blocker(),
        };
        let plan = Self {
            reason,
            requested,
            aux,
        };
        if let Some(rl) = crate::runlog::log() {
            rl.note(
                "df_guess",
                serde_json::json!({
                    "run": plan.run(),
                    "reason": plan.reason,
                    "aux": plan.aux,
                }),
            );
        }
        Ok(plan)
    }
}

/// Built-in default ladder: stall/divergence abort on every rung, level-shift
/// escalation, density carried forward. Tuned from CCuN/aTZ measurements
/// (2026-07-08): rung 1 alone banks CCuN in <1 min. J/K is inherited from the
/// base config, never substituted — see `default_ladder_from`.
pub fn default_ladder() -> Vec<Rung> {
    default_ladder_from(&RhfConfig::default())
}

/// Same efficacy-ordered escalation as `default_ladder`, but every rung
/// starts from a caller-supplied `base` (e.g. a `RhfConfig` carrying a
/// user's flat `[scf]` TOML settings) instead of `RhfConfig::default()`.
/// `max_iter`/level-shift/DIIS-flavor/newton-trigger/smearing are
/// still escalated per rung exactly as in `default_ladder`; any other field
/// already set on `base` (mom_after_iter, xc, energy_conv, ...) is carried
/// through unchanged on every rung. Keeps `ferric-cli`'s empty-`[[scf.ladder]]`
/// fallback (`ScfCfg::build_ladder`) from silently drifting out of sync with
/// this ladder's shape.
///
/// # J/K is NOT substituted
///
/// This ladder used to force `df_j_aux`/`df_k_aux` to `def2-universal-jkfit`
/// whenever the base left them unset, silently converting an exact 4-index
/// `kind="rhf"` run into an RI-JK one. That changes the METHOD, not just the
/// convergence strategy: the same TOML run through the CLI (laddered) and
/// through `solve_rhf` directly (not laddered) then disagreed by the RI
/// fitting error (~1e-4 Ha on water/STO-3G) with nothing in the output
/// explaining why. Density fitting is a user-visible accuracy trade and must
/// be opted into explicitly (`[scf] df_j_aux`/`df_k_aux`, or the `RhfConfig`
/// fields). The ladder now escalates only *convergence* knobs and inherits
/// whatever J/K the caller chose.
pub fn default_ladder_from(base: &RhfConfig) -> Vec<Rung> {
    let rung = |level_shift: f64, max_iter: usize| {
        let mut c = base.clone();
        c.level_shift = level_shift;
        c.max_iter = max_iter;
        c.stall_window = Some(15);
        c.divergence_tol = Some(0.5);
        c
    };
    // Efficacy-ordered escalation: cheapest+most-effective first, adding a
    // convergence accelerator per rung only when the previous one didn't
    // converge. The MINAO guess (now the default in `solve_rhf`) makes rung 0
    // suffice for the large majority; the later rungs are for hard cases
    // (heavy-atom / near-degenerate-d-manifold closed shells).
    //   rung 0: MINAO guess + plain DIIS            (default; most molecules)
    //   rung 1: + ADIIS-early → DIIS-late           (robust far from convergence)
    //   rung 2: + virtual-block level shift 0.5     (damps overshooting rotation)
    //   rung 3: + level shift 1.0 and SOSCF tail    (quadratic tail once err small)
    //   rung 4: + Fermi smearing σ=0.01 Ha          (near-degenerate d-manifold)
    let with =
        |mut c: RhfConfig, flavor: crate::diis::DiisFlavor, newton: f64, smear: Option<f64>| {
            c.diis_flavor = flavor;
            c.newton_trigger = newton;
            c.smearing_sigma = smear;
            c
        };
    use crate::diis::DiisFlavor::{Adiis, Pulay};
    vec![
        Rung {
            config: rung(0.0, 60),
            restart: false,
        },
        Rung {
            config: with(rung(0.0, 60), Adiis, 0.0, None),
            restart: false,
        },
        Rung {
            config: with(rung(0.5, 60), Adiis, 0.0, None),
            restart: false,
        },
        Rung {
            config: with(rung(1.0, 80), Adiis, 1e-3, None),
            restart: false,
        },
        Rung {
            config: with(rung(0.5, 100), Pulay, 1e-3, Some(0.01)),
            restart: false,
        },
    ]
}

/// Level-shift escalation ladder for a KS-DFT (or any) base config, carrying
/// the base's `xc` / DFT-grid / DF-JK-aux settings into every rung.
///
/// `default_ladder()` does NOT set `xc`, so it cannot be reused verbatim for
/// KS-DFT: it would discard the functional. This builder starts from the
/// caller's `base` (so `xc`, `dft_grid`, `nlc_grid`, and any explicit DF-JK aux
/// survive) and layers on the same 0 → 0.5 → 1.0 level-shift escalation plus
/// stall/divergence early-abort. It fixes the DF-B3LYP DIIS limit-cycle
/// (docs/profiles-2026-07-14.md finding (2)) the exact same way the virtual-
/// block level shift fixes closed-shell heavy-atom RHF divergence: KS-DFT
/// closed-shell IS `solve_rhf` with `cfg.xc = Some(...)`, so the shift damps
/// the same overshooting orbital rotation.
///
/// DF-JK aux is auto-defaulted to `def2-universal-jkfit` only when the base
/// leaves it unset AND a functional is present (hybrids/RSH need K; pure DFT
/// still benefits from RI-J) — a bare-HF base with no aux keeps direct J/K.
/// The defaults are [`crate::options::ks_jk_fit_defaults`] (so no RI-K
/// default under COSX), the rule the Kohn-Sham entry points apply.
pub fn ksdft_ladder(base: &RhfConfig) -> Vec<Rung> {
    let mk = |level_shift: f64, max_iter: usize| {
        let mut c = base.clone();
        c.level_shift = level_shift;
        c.max_iter = max_iter;
        c.stall_window = Some(15);
        c.divergence_tol = Some(0.5);
        if c.xc.is_some() {
            // The Kohn-Sham JK-fit defaults and the RIJCOSX rule, from their
            // one home in `crate::options` (what the KS entry points apply).
            let (j, k) = crate::options::ks_jk_fit_defaults(
                c.k_builder,
                c.df_j_aux.take(),
                c.df_k_aux.take(),
                AuxBasis::default_jk(),
            );
            (c.df_j_aux, c.df_k_aux) = (Some(j), k);
        }
        c
    };
    // Efficacy-ordered escalation, same shape as default_ladder() but carrying
    // the KS functional/grid through every rung. Rung 0 honors the caller's own
    // level_shift/max_iter; later rungs add a convergence accelerator each and
    // only run if the previous rung stalled.
    //   0: caller's shift + plain DIIS
    //   1: + ADIIS-early → DIIS-late
    //   2: + level shift ≥0.5
    //   3: + level shift +0.5 and SOSCF tail (skipped internally for RSH/meta-GGA)
    //   4: + Fermi smearing σ=0.01 Ha (near-degenerate d-manifold last resort)
    let ls0 = base.level_shift;
    let acc =
        |mut c: RhfConfig, flavor: crate::diis::DiisFlavor, newton: f64, smear: Option<f64>| {
            c.diis_flavor = flavor;
            c.newton_trigger = newton;
            c.smearing_sigma = smear;
            c
        };
    use crate::diis::DiisFlavor::{Adiis, Pulay};
    vec![
        Rung {
            config: mk(ls0, base.max_iter),
            restart: false,
        },
        Rung {
            config: acc(mk(ls0, 60), Adiis, 0.0, None),
            restart: false,
        },
        Rung {
            config: acc(mk(ls0.max(0.5), 60), Adiis, 0.0, None),
            restart: false,
        },
        Rung {
            config: acc(mk(ls0.max(0.5) + 0.5, 80), Adiis, 1e-3, None),
            restart: false,
        },
        Rung {
            config: acc(mk(ls0.max(0.5), 100), Pulay, 1e-3, Some(0.01)),
            restart: false,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;

    /// The fitted pre-stage never writes into the slot a following gradient
    /// reads: its config drops the exact stage's hand-off, and changes only
    /// the J/K route and the iteration policy otherwise.
    #[test]
    fn the_pre_stage_config_carries_no_raw_handoff() {
        let base = crate::raw_handoff::with_fresh_handoff(&RhfConfig::default());
        assert!(base.raw_handoff.is_some());
        let df = df_pre_stage_config(&base, DF_GUESS_DEFAULT_AUX, true).unwrap();
        assert!(df.raw_handoff.is_none());
        assert_eq!(
            df.df_j_aux.as_ref().map(crate::options::AuxBasis::label),
            Some(DF_GUESS_DEFAULT_AUX)
        );
        assert_eq!(
            df.df_k_aux.as_ref().map(crate::options::AuxBasis::label),
            Some(DF_GUESS_DEFAULT_AUX)
        );
    }

    #[test]
    fn a_requested_pre_stage_is_never_skipped() {
        let skip = PreStagePolicy::Skip("too costly".into());
        assert_eq!(as_requested(skip.clone(), true), PreStagePolicy::Loose);
        assert_eq!(as_requested(skip.clone(), false), skip);
        for p in [PreStagePolicy::Tight, PreStagePolicy::Loose] {
            assert_eq!(as_requested(p.clone(), true), p);
            assert_eq!(as_requested(p.clone(), false), p);
        }
        assert!(!PRE_STAGE_REQUESTED.with(std::cell::Cell::get));
        let inside = |requested| {
            with_df_guess_requested(requested, || PRE_STAGE_REQUESTED.with(std::cell::Cell::get))
        };
        assert!(inside(true));
        assert!(!inside(false));
        assert!(!PRE_STAGE_REQUESTED.with(std::cell::Cell::get));
    }

    /// A Kohn-Sham pre-stage integrates on the coarse grid unless the SCF's
    /// own grid is no finer; the iteration policy follows `tight`.
    #[test]
    fn the_pre_stage_runs_on_the_coarse_grid_and_the_given_policy() {
        use ferric_dft::grid::AtomicGridConfig;
        let (r, a) = DF_GUESS_GRID;
        let size = |g: &AtomicGridConfig| (g.n_radial, g.n_angular);
        assert_eq!(size(&pre_stage_grid(None)), (r, a));
        let fine = AtomicGridConfig::production_sized(99, 590);
        assert_eq!(size(&pre_stage_grid(Some(&fine))), (r, a));
        let small = AtomicGridConfig::production_sized(40, 86);
        assert_eq!(size(&pre_stage_grid(Some(&small))), (40, 86));

        let ks = RhfConfig {
            xc: Some("PBE0".into()),
            dft_grid: Some(AtomicGridConfig::production_sized(75, 302)),
            ..RhfConfig::default()
        };
        if std::env::var_os("FERRIC_DF_GUESS_TIGHT").is_none() {
            let tight = df_pre_stage_config(&ks, DF_GUESS_DEFAULT_AUX, true).unwrap();
            assert_eq!(tight.dft_grid.as_ref().map(size), Some((r, a)));
            assert_eq!(tight.density_conv, ks.density_conv);
            assert_eq!(tight.max_iter, DF_GUESS_TIGHT_MAX_ITER);
            let loose = df_pre_stage_config(&ks, DF_GUESS_DEFAULT_AUX, false).unwrap();
            assert!(loose.density_conv > ks.density_conv);
            assert_eq!(loose.max_iter, DF_GUESS_MAX_ITER);
        }
        // Hartree-Fock has no grid to coarsen.
        let hf = df_pre_stage_config(&RhfConfig::default(), DF_GUESS_DEFAULT_AUX, true).unwrap();
        assert!(hf.dft_grid.is_none());
    }

    #[test]
    fn ladder_converges_water_first_rung() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let ladder = vec![Rung {
            config: RhfConfig::default(),
            restart: false,
        }];
        let lr = solve_rhf_ladder(&ctx, &mol, &prep, op, &bounds, &ladder).unwrap();
        assert!(lr.converged);
        assert_eq!(lr.rung_reached, 0);
        assert_eq!(lr.rung_outcomes.len(), 1);
    }

    /// Rung 0 is given one iteration, so the ladder must escalate: the config
    /// returned is the escalated rung's (ADIIS, that rung's own `max_iter`),
    /// not the caller's.
    #[test]
    fn solve_ksdft_ladder_returns_the_config_of_the_rung_that_converged() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        let ctx = ParallelContext::default();
        let base = RhfConfig {
            max_iter: 1,
            ..Default::default()
        };
        let (lr, reached) = solve_ksdft_ladder(&ctx, &mol, &prep, &bounds, &base).unwrap();
        assert!(lr.converged);
        assert_eq!(lr.rung_reached, 1, "one iteration cannot converge rung 0");
        let rung = &ksdft_ladder(&base)[1].config;
        assert_eq!(reached.diis_flavor, crate::diis::DiisFlavor::Adiis);
        assert_eq!(reached.max_iter, rung.max_iter);
        assert_ne!(reached.max_iter, base.max_iter);
    }

    #[test]
    fn ladder_carries_density_to_second_rung() {
        // Both rungs disable the SAD default guess (use_sad_guess:false), so
        // rung 2 can ONLY start from a good density if the ladder's
        // carry-forward wiring (`cfg.init_guess_density = Some(carried)` in
        // `solve_rhf_ladder`) actually injects rung 1's final density. If that
        // block were deleted, rung 2 would fall back to the cold hcore guess
        // instead (SAD is off), which needs 8 iterations to converge on
        // water/STO-3G (measured) -- more than rung 2's max_iter budget below.
        //
        // Rung 1 is capped at 3 iters: a real partial SCF run from hcore that
        // does NOT converge (exits MaxIter) but leaves a much-improved density.
        // Rung 2 is capped at 6 iters: measured to be exactly enough to
        // converge when seeded with rung 1's 3-iter density, but NOT enough
        // for a cold-hcore run (which needs 8). This makes the test fail if
        // carry-forward is broken: rung 2 would hit MaxIter too and the ladder
        // would never converge.
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let ladder = vec![
            Rung {
                config: RhfConfig {
                    use_sad_guess: false,
                    max_iter: 3,
                    ..Default::default()
                },
                restart: false,
            },
            Rung {
                config: RhfConfig {
                    use_sad_guess: false,
                    max_iter: 6,
                    ..Default::default()
                },
                restart: false,
            },
        ];
        let lr = solve_rhf_ladder(&ctx, &mol, &prep, op, &bounds, &ladder).unwrap();
        assert!(
            lr.converged,
            "ladder should converge by rung 2 if carry-forward seeds it with rung 1's density"
        );
        assert_eq!(lr.rung_reached, 1, "should have advanced to rung 2");
        assert_eq!(
            lr.rung_outcomes[0].exit,
            ScfExit::MaxIter,
            "rung 1 must NOT converge in only 3 iters from cold hcore"
        );
        assert!(
            lr.rung_outcomes[1].iters <= 6,
            "rung 2 should converge within its 6-iter budget only because it inherited rung 1's density; \
             got {} iters (exit={:?}) -- carry-forward may be broken",
            lr.rung_outcomes[1].iters, lr.rung_outcomes[1].exit
        );
    }

    #[test]
    fn default_ladder_does_not_inject_dfjk_aux() {
        let l = default_ladder();
        assert!(l.len() >= 3);
        // The ladder must NOT silently switch J/K to density fitting: RI-JK is a
        // user-visible accuracy trade (~1e-4 Ha on water/STO-3G) and is opt-in
        // via [scf] df_j_aux/df_k_aux. `RhfConfig::default()` leaves both unset,
        // so every rung must too. See `default_ladder_from`'s "J/K is NOT
        // substituted" doc.
        assert!(
            l.iter().all(|r| r.config.df_j_aux.is_none()),
            "ladder must not inject DF-J aux when the base left it unset"
        );
        assert!(
            l.iter().all(|r| r.config.df_k_aux.is_none()),
            "ladder must not inject DF-K aux when the base left it unset"
        );
        assert_eq!(l[0].config.level_shift, 0.0);
        assert_eq!(
            l[1].config.level_shift, 0.0,
            "rung 1 adds ADIIS, not level shift yet"
        );
        assert!(l[2].config.level_shift > 0.0, "rung 2 must add level shift");
        assert!(!l[2].restart, "rung 2 must inherit density");
    }

    /// KS-DFT (B3LYP) via the level-shift ladder: benzene/def2-SVP, the
    /// workload from docs/profiles-2026-07-14.md finding (2).
    ///
    /// KS-DFT closed-shell IS `solve_rhf` with `cfg.xc = Some(...)`, so the same
    /// virtual-block level-shift ladder that fixes heavy-atom RHF divergence
    /// applies unchanged — `ksdft_ladder` clones the B3LYP base into every rung
    /// (carrying `xc` / DFT grid / DF-JK aux). This guards two things:
    ///
    ///  1. `ksdft_ladder` produces a working ladder for a hybrid functional
    ///     (functional/grid/aux survive the clone into each rung — a regression
    ///     that dropped `xc` would silently run bare HF and give ~-230.7 Ha).
    ///  2. The B3LYP SCF converges via the ladder and lands the expected energy
    ///     (rung 1's level_shift=0 already suffices on this well-behaved system
    ///     under the ΔP convergence gate — the escalation rungs are the harder-
    ///     system safety net, exercised by unit tests on synthetic stalls).
    ///
    /// Ignored by default (~10 s release: production (75,110) grid × 12 atoms).
    #[test]
    #[ignore] // ~10 s release: benzene/def2-SVP B3LYP, production DFT grid
    fn benzene_dfb3lyp_ksdft_ladder_converges() {
        let mol = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let bs = basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();

        // Base config mirrors the CLI ksdft path: B3LYP + DF-JK, max_iter=100.
        let base = RhfConfig {
            xc: Some("B3LYP".to_string()),
            max_iter: 100,
            ..Default::default()
        };
        let ladder = ksdft_ladder(&base);
        // Every rung must keep the functional (else it silently runs bare HF).
        assert!(
            ladder
                .iter()
                .all(|r| r.config.xc.as_deref() == Some("B3LYP")),
            "ksdft_ladder must carry xc into every rung"
        );
        assert!(
            ladder[0].config.df_k_aux.is_some(),
            "hybrid needs RI-K aux auto-defaulted"
        );

        let lr = solve_rhf_ladder(&ctx, &mol, &prep, op, &bounds, &ladder).unwrap();
        assert!(
            lr.converged,
            "B3LYP ladder must converge benzene (reached rung {})",
            lr.rung_reached
        );
        // Sanity vs the profiling run's last energy (-232.0846616020); a bare-HF
        // regression would land near -230.78 instead.
        assert!(
            (lr.result.energy - (-232.0846729516)).abs() < 1e-3,
            "B3LYP/def2-SVP benzene E={:.10}, expected ~-232.0847",
            lr.result.energy
        );
    }

    /// `ksdft_ladder` structural guarantees (fast, no SCF): carries the base's
    /// functional/grid into every rung, escalates the level shift, and layers
    /// stall/divergence early-abort on top.
    /// The rungs' JK-fit defaults equal the copy `ksdft_ladder` kept before
    /// it called `options::ks_jk_fit_defaults` (the oracle below, verbatim),
    /// for every combination of functional, aux settings and builder.
    #[test]
    fn ksdft_ladder_jk_defaults_match_its_old_copy() {
        use crate::options::KBuilderKind;
        let old = |c: &mut RhfConfig| {
            if c.xc.is_some() {
                if c.df_j_aux.is_none() {
                    c.df_j_aux =
                        Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
                }
                // RIJCOSX: COSX replaces RI-K, so no RI-K default under it.
                if c.df_k_aux.is_none() && c.k_builder != Some(KBuilderKind::Cosx) {
                    c.df_k_aux =
                        Some(crate::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
                }
            }
        };
        let auxes = [None, Some(""), Some("cc-pvtz-jkfit")];
        let kinds = [
            None,
            Some(KBuilderKind::Direct),
            Some(KBuilderKind::Link),
            Some(KBuilderKind::Cosx),
        ];
        for xc in [None, Some("PBE"), Some("B3LYP")] {
            for j in auxes {
                for k in auxes {
                    for kb in kinds {
                        let base = RhfConfig {
                            xc: xc.map(str::to_string),
                            df_j_aux: j.map(|a| crate::options::AuxBasis::parse(a).unwrap()),
                            df_k_aux: k.map(|a| crate::options::AuxBasis::parse(a).unwrap()),
                            k_builder: kb,
                            ..RhfConfig::default()
                        };
                        let mut want = base.clone();
                        old(&mut want);
                        for rung in ksdft_ladder(&base) {
                            let c = rung.config;
                            let case = format!("{xc:?} {j:?} {k:?} {kb:?}");
                            assert_eq!(c.df_j_aux, want.df_j_aux, "{case}");
                            assert_eq!(c.df_k_aux, want.df_k_aux, "{case}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ksdft_ladder_carries_xc_and_escalates() {
        let grid = ferric_dft::grid::AtomicGridConfig {
            n_radial: 99,
            n_angular: 302,
            ..Default::default()
        };
        let base = RhfConfig {
            xc: Some("PBE".to_string()),
            dft_grid: Some(grid.clone()),
            max_iter: 42,
            ..Default::default()
        };
        let l = ksdft_ladder(&base);
        // Efficacy-ordered: 5 rungs (guess+DIIS → +ADIIS → +shift → +shift+SOSCF
        // → +smearing).
        assert_eq!(l.len(), 5);
        // xc + custom grid survive into every rung.
        for r in &l {
            assert_eq!(r.config.xc.as_deref(), Some("PBE"));
            let g = r.config.dft_grid.as_ref().expect("grid carried");
            assert_eq!((g.n_radial, g.n_angular), (99, 302));
            assert_eq!(r.config.stall_window, Some(15));
            assert_eq!(r.config.divergence_tol, Some(0.5));
            assert!(!r.restart, "rungs inherit density");
        }
        // Rung 0 respects the caller's max_iter and no shift. The level shift is
        // introduced from rung 2 onward (rung 1 adds ADIIS, not a shift).
        assert_eq!(l[0].config.level_shift, 0.0);
        assert_eq!(l[0].config.max_iter, 42);
        assert_eq!(l[1].config.diis_flavor, crate::diis::DiisFlavor::Adiis);
        assert!(l[2].config.level_shift > 0.0, "rung 2 adds the level shift");
        assert!(l[3].config.level_shift > l[2].config.level_shift);
        assert!(l[3].config.newton_trigger > 0.0, "rung 3 adds SOSCF");
        assert!(l[4].config.smearing_sigma.is_some(), "rung 4 adds smearing");
        // Pure PBE (no exact exchange) still gets RI-J auto-defaulted for speed.
        assert!(
            l[0].config.df_j_aux.is_some(),
            "RI-J auto-defaulted when xc set"
        );
    }

    /// A bare-HF base (no xc) must NOT get DF-JK aux auto-forced by ksdft_ladder
    /// — that's the `default_ladder` use-case; ksdft_ladder leaves HF J/K as the
    /// caller set them (here: unset → direct J/K).
    #[test]
    fn ksdft_ladder_bare_hf_keeps_direct_jk() {
        let base = RhfConfig::default(); // no xc, no aux
        let l = ksdft_ladder(&base);
        assert!(l[0].config.xc.is_none());
        assert!(l[0].config.df_j_aux.is_none(), "bare HF keeps direct J");
        assert!(l[0].config.df_k_aux.is_none(), "bare HF keeps direct K");
    }

    /// STALE REFERENCE — re-derive before trusting. The `-1731.3137` expectation
    /// and the "~1-2 min" runtime were both measured when `default_ladder_from`
    /// silently forced `def2-universal-jkfit` DF-JK. That substitution has been
    /// removed (density fitting is a method choice, not a convergence knob), so
    /// this now runs EXACT 4-index J/K on a Cu complex at aug-cc-pVTZ. Two
    /// consequences, neither verified: (a) the energy shifts by the RI fitting
    /// error the reference baked in — the 1e-2 Ha tolerance is loose enough that
    /// it may still pass by luck rather than by correctness; (b) exact 4-index on
    /// a heavy-atom diffuse-basis system is far more expensive than the budgeted
    /// 1-2 min. Kept `#[ignore]`d and flagged rather than silently left wrong.
    /// To restore the original intent, set `df_j_aux`/`df_k_aux` explicitly on
    /// the base config here and re-derive the reference energy.
    #[test]
    #[ignore] // STALE: see doc above — reference predates DF-JK removal
    fn ccun_atz_default_ladder_converges() {
        let xyz =
            "3\nmol\nC 0.0000 0.0000 0.0000\nN 0.0000 0.0000 1.158\nCu 0.0000 0.0000 -1.832\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("aug-cc-pvtz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &prep).unwrap();
        let ctx = ParallelContext::default();
        let lr = solve_rhf_ladder(&ctx, &mol, &prep, op, &bounds, &default_ladder()).unwrap();
        assert!(lr.converged, "CCuN/aTZ must converge via default ladder");
        assert!(
            (lr.result.energy - (-1731.3137)).abs() < 1e-2,
            "CCuN/aTZ E={:.6}, expected ~-1731.3137",
            lr.result.energy
        );
        assert_eq!(lr.rung_reached, 0, "DF-JK rung 1 should suffice for CCuN");
    }
}
