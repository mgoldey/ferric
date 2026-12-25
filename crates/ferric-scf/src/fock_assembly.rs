//! Shared J/K route decision and exchange-assembly helpers for all six SCF
//! variants.
//!
//! `solve_rhf` (RHF + RKS), `solve_uhf` (UHF + UKS) and `solve_rohf`
//! (ROHF + ROKS) each assemble F = H + J − (exact-exchange mix) with the same
//! two exchange shapes:
//!
//! - **RSH** (ω > 0): K_total(D) = c_SR·K[erfc(ω)](D) + c_LR·K[erf(ω)](D),
//!   contracted per iteration from two geometry-only [`DfK`] fitters that are
//!   built once before the SCF loop.
//! - **HF / plain hybrid**: one K(D) folded in with a scalar exchange fraction
//!   (a single `f.scaled_add(-c, &k)` at the call site — no helper needed).
//!
//! # The J/K route
//!
//! [`resolve_jk_route`] turns `df_j_aux`, `df_k_aux`, `k_builder`, the
//! exchange mix and the spin case into the builders the SCF runs
//! ([`JkRoute`]). The three solvers build exactly what it returns, record it
//! in `ScfResult::df_jk` (via [`JkRoute::record`]), and the certificate and
//! the CLI's `SCF J/K` line read the same decision back. Every combination:
//!
//! | `df_j_aux` unset or `""` | `df_j_aux = name` |
//! |---|---|
//! | four-centre J | RI-J on `name` |
//!
//! J does not depend on ω: a range-separated hybrid fits J exactly as a
//! global hybrid does, in all three solvers.
//!
//! | Functional | `df_k_aux` unset or `""` | `df_k_aux = name` |
//! |---|---|---|
//! | none (HF), global hybrid | exact K | RI-K on `name` |
//! | pure (no exact exchange) | no K | no K (the fit is dropped) |
//! | range-separated (ω > 0) | exact SR/LR pair ([`ExactRsh`]) | SR/LR pair on `name` |
//!
//! Both tables hold for every solver. An unset `df_k_aux` beside an `rsh_*`
//! key that keeps one band of a range-separated exchange on a fitter
//! ([`keeps_an_rsh_fitter`]) fits that band on `def2-universal-jkfit`. The
//! fitted defaults of optimizations and frequencies are the front ends'
//! (`crate::scf_jk::defaults`), written into the config.
//!
//! "exact K" is the four-centre builder, or the pluggable one `k_builder`
//! names. `k_builder` is honoured only where exchange is not density-fitted:
//!
//! - `"cosx"`: replaces the ω = 0 exchange of HF and global hybrids, beside
//!   RI-J where `df_j_aux` names a fit (the RIJCOSX composite).
//!   A NAMED `df_k_aux` next to it is an error. Ignored
//!   (with a warning) for pure and range-separated functionals.
//! - `"link"`: beside four-centre J, J is built in LinK's own pass
//!   (`KBuilder::build_jk`, `KBuilder::build_jk_open`); beside RI-J it builds
//!   K alone. It builds both bands of an exact range-separated pair. Ignored,
//!   with a warning, under a named RI-K.
//! - `"direct"`, or unset: the combined direct four-centre builder, which
//!   `eri` may serve from the in-core store. No solver takes `"link"` or
//!   `"cosx"` unless the config names it.
//!
//! Before this module each solver carried its own verbatim copy of the RSH
//! fitter-pair construction and the per-density RSH fold, so an exchange-
//! assembly fix had to be applied three times in parallel (2026-07-22: the
//! in-place no-clone Fock assembly landed as three identical edits). New
//! exchange-assembly changes go HERE, once, and reach RHF/UHF/ROHF and their
//! KS variants together.
//!
//! Known remaining duplication, deliberately NOT unified here: each solver
//! still hand-rolls its builder construction (combined `DirectJK` in RHF,
//! per-spin `DfK`/`DirectK` in UHF, `DirectJ`+`DirectK` in ROHF) and its
//! iteration-loop scaffolding (DIIS error, COSMO/PCM hooks, convergence
//! bookkeeping). Those differences are behavioral, not cosmetic, and the loops
//! are convergence-critical — folding them into one spin-generic driver is a
//! separate, carefully-validated refactor, not a drive-by extraction.

use crate::df_j::{DfJ, ResolvedRiJPrecision, RiJPrecision};
use crate::df_k::{DfK, PairRoute};
use crate::fock::KBuilder;
use crate::options::{AuxBasis, KBuilderKind};
use crate::rank_agree::agree_ok;
use crate::split_rij::RiJ;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::packed_len;
use ferric_integrals::three_index_source::{jk_storage, JkPlacement, JkStorage};
use ndarray::Array2;

/// What a failed (or elsewhere failed) multi-rank RI-J set-up names.
const RI_J_SET_UP: &str = "RI-J set-up on several ranks";

/// Default JK-fit auxiliary basis when the caller hasn't set one (the same
/// default the solvers use for RI-J/RI-K auto-selection).
pub(crate) const DEFAULT_JK_AUX: &str = crate::options::DEFAULT_JK_AUX;

/// The exchange a solver's functional asks for, as the J/K route reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JkExchange {
    /// Whether a molecular XC functional is active (`config.xc`); `false` for
    /// Hartree-Fock and for an injected (periodic) XC, whose route is all
    /// exact by construction (`rhf::validate_injected`).
    pub functional: bool,
    /// The exact-exchange mix (`KMix::default()` = HF).
    pub k_mix: ferric_dft::xc_trait::KMix,
}

impl JkExchange {
    /// The exchange `config` asks for, read the way the solvers read it:
    /// `config.xc` through libxc, with `config.xc_omega` replacing ω. An
    /// unresolvable name counts as Hartree-Fock exchange (the SCF itself
    /// reports the bad name).
    pub fn from_config(config: &crate::rhf::RhfConfig) -> Self {
        let Some(name) = config.xc.as_deref() else {
            return JkExchange {
                functional: false,
                k_mix: ferric_dft::xc_trait::KMix::default(),
            };
        };
        let def = match config.xc_omega {
            Some(w) => ferric_dft::libxc::xc_def_from_name_nspin_omega(name, 1, w),
            None => ferric_dft::libxc::xc_def_from_name(name),
        };
        JkExchange {
            functional: true,
            k_mix: def.map_or_else(
                |_| ferric_dft::xc_trait::KMix::default(),
                |d| ferric_dft::libxc::k_mix_from_xc_def(&d),
            ),
        }
    }

    /// Whether the SCF consumes exact exchange at all: HF, a global hybrid or
    /// a range-separated hybrid. `false` only for a pure functional.
    pub fn k_consumed(&self) -> bool {
        !self.functional || self.k_mix.sr > 0.0 || self.k_mix.omega > 0.0
    }
}

/// The J/K builders an SCF runs, resolved once by [`resolve_jk_route`] (see
/// the module table).
#[derive(Clone, Debug, PartialEq)]
pub struct JkRoute {
    /// Auxiliary basis of RI-J, or `None` for four-centre J.
    pub j_aux: Option<crate::FitBasis>,
    /// Auxiliary basis of the ω = 0 RI-K (HF / global-hybrid exchange), or
    /// `None` when that exchange is exact, COSX, or not consumed.
    pub k_aux: Option<crate::FitBasis>,
    /// Range-separated exchange: aux basis and ω of the SR/LR `DfK` pair.
    pub rsh_pair: Option<(crate::FitBasis, f64)>,
    /// `k_builder = "cosx"` supplies the ω = 0 exchange in place of RI-K.
    pub cosx_k: bool,
    /// The ω = 0 four-centre or pluggable K builder is not used: exchange is
    /// density-fitted, or range-separated (the fitted pair or the exact
    /// one), or a requested fit was dropped because the functional uses no
    /// exact exchange.
    pub k_own_route: bool,
    /// Whether the SCF consumes exact exchange ([`JkExchange::k_consumed`]).
    pub k_consumed: bool,
    /// ω of the functional (0 for HF, pure and global hybrids).
    pub omega: f64,
}

/// Whether a range-separated exchange key of `config` keeps one band on a
/// density fitter: `rsh_sr_exchange = "link"` (the long-range one),
/// `rsh_lr_exchange`, `rsh_lr_anchor` and `rsh_sr_ace`.
pub(crate) fn keeps_an_rsh_fitter(config: &crate::rhf::RhfConfig, omega: f64) -> bool {
    config.rsh_sr_exchange == RshSrExchange::Link || crate::rsh_lr::nondefault_route(config, omega)
}

/// The aux basis of a range-separated SR/LR fitter pair: `df_k_aux`, or
/// `DEFAULT_JK_AUX` where it is unset and another key keeps a fitter
/// ([`keeps_an_rsh_fitter`]). `None`: both bands from the four-centre
/// integrals ([`ExactRsh`]). One rule for `build_rsh_dfk_pair` and the route.
pub(crate) fn rsh_pair_aux(config: &crate::rhf::RhfConfig, omega: f64) -> Option<crate::FitBasis> {
    match &config.df_k_aux {
        Some(a) => a.fit().cloned(),
        None => keeps_an_rsh_fitter(config, omega).then(crate::FitBasis::default_jk),
    }
}

/// Resolve the J/K route of an SCF: what `config`'s `df_j_aux`, `df_k_aux`
/// and `k_builder` mean for `exchange`, in every solver. The tables in the
/// module doc list every case.
///
/// `Err` for `k_builder = "cosx"` next to a fitted `df_k_aux` (two builders
/// for one exchange matrix, `cosx_replaces_df_k`).
pub fn resolve_jk_route(
    config: &crate::rhf::RhfConfig,
    exchange: JkExchange,
) -> Result<JkRoute, FerricError> {
    let omega = exchange.k_mix.omega;
    let k_consumed = exchange.k_consumed();
    let named = |a: &Option<AuxBasis>| a.as_ref().and_then(AuxBasis::fit).cloned();
    // The K that a single ω = 0 exchange builder supplies reaches F only for
    // HF and global hybrids; a range-separated hybrid takes its exchange
    // from the SR/LR pair, a pure functional takes none.
    let k_single_consumed = k_consumed && omega == 0.0;
    let cosx_k = cosx_replaces_df_k(
        config.k_builder,
        config.df_k_aux.as_ref(),
        k_single_consumed,
    )?;
    let k_aux = if k_single_consumed && !cosx_k {
        named(&config.df_k_aux)
    } else {
        None
    };
    let named_k = named(&config.df_k_aux).is_some();
    let rsh_pair = if omega > 0.0 {
        rsh_pair_aux(config, omega).map(|a| (a, omega))
    } else {
        None
    };
    Ok(JkRoute {
        j_aux: named(&config.df_j_aux),
        k_own_route: k_aux.is_some() || omega > 0.0 || (!k_consumed && named_k),
        k_aux,
        rsh_pair,
        cosx_k,
        k_consumed,
        omega,
    })
}

impl JkRoute {
    /// The record of this route in `ScfResult::df_jk` (`None` when nothing is
    /// fitted). `ri_j_precision` is what the RI-J tensor was stored at.
    pub fn record(
        &self,
        op: Operator,
        budget_bytes: usize,
        ri_j_precision: RiJPrecision,
    ) -> Option<crate::result::DfJkRoute> {
        crate::result::DfJkRoute::from_scf(
            self.j_aux.as_ref(),
            self.k_aux.as_ref(),
            self.rsh_pair.as_ref().map(|(a, w)| (a, *w)),
            op,
            budget_bytes,
            ri_j_precision,
        )
    }

    /// Whether `record` (an SCF's `df_jk`) names the same fitted builders as
    /// this route: the RI-J aux, the ω = 0 RI-K aux and the SR/LR pair.
    /// Storage precisions are not part of the route.
    pub fn matches_record(&self, record: Option<&crate::result::DfJkRoute>) -> bool {
        match record {
            None => self.j_aux.is_none() && self.k_aux.is_none() && self.rsh_pair.is_none(),
            Some(r) => r.j_aux == self.j_aux && r.k_aux == self.k_aux && r.rsh_k == self.rsh_pair,
        }
    }

    /// The pluggable exchange builder (`"link"` / `"cosx"`) this route runs
    /// for `k_builder`, or `None`: the decision of `resolve_k_builder` and
    /// `narrow_k_builder_to_supported` without their warnings, for readers
    /// that describe a finished run (the certificate).
    pub fn pluggable_k(&self, k_builder: Option<KBuilderKind>) -> Option<KBuilderKind> {
        let kind = k_builder.filter(|k| *k != KBuilderKind::Direct)?;
        if self.rsh_is_exact() {
            // LinK builds both bands ([`ExactRsh::link`]).
            return (kind == KBuilderKind::Link).then_some(kind);
        }
        (!self.k_own_route && self.k_consumed && self.omega <= 0.0).then_some(kind)
    }

    /// Range-separated exchange with neither band fitted (`ExactRsh`).
    pub fn rsh_is_exact(&self) -> bool {
        self.omega > 0.0 && self.rsh_pair.is_none()
    }

    /// The pluggable ω = 0 exchange builder the solver constructs for
    /// `k_builder`, warning when this route runs something else in its
    /// place. `None` for the exact range-separated pair too, which runs
    /// `"direct"` or `"link"` itself.
    pub(crate) fn construct_k(&self, k_builder: Option<KBuilderKind>) -> Option<KBuilderKind> {
        let kb = k_builder?;
        if self.rsh_is_exact() {
            if kb == KBuilderKind::Cosx {
                eprintln!(
                    "[ferric] warning: k_builder = \"cosx\" is IGNORED because the short-range \
                     and long-range exchange of this functional are built from the exact \
                     four-centre integrals; rsh_lr_exchange = \"cosx\" is the COSX route of a \
                     range-separated functional"
                );
            }
            return None;
        }
        let kind = resolve_k_builder(
            Some(kb),
            self.k_own_route,
            self.k_aux.is_some(),
            self.k_consumed,
            self.omega,
        );
        narrow_k_builder_to_supported(kind, self.k_consumed, self.omega)
    }
}

/// The two budgets of a density-fitted J/K set-up.
#[derive(Clone, Copy, Debug)]
pub struct JkBudget {
    /// What the tensors may hold (admission and storage tiers).
    pub live: usize,
    /// What the route is chosen from
    /// ([`ferric_core::memory::resolve_numeric_budget`]).
    pub numeric: ferric_core::memory::BudgetResolution,
    /// Where the raw tensors are kept (`RhfConfig::storage`).
    pub storage: JkStorage,
}

impl JkBudget {
    /// `live` bytes for the tensors, kept under `storage`, the route from the
    /// config's budget (`RhfConfig::three_index_budget_bytes`, 0 when unset).
    pub fn new(live: usize, config_bytes: usize, storage: JkStorage) -> Self {
        let set = crate::rhf::set_three_index_budget(config_bytes);
        Self {
            live,
            numeric: ferric_core::memory::resolve_numeric_budget(set),
            storage,
        }
    }

    /// Half of each: J beside a K that keeps the other half.
    fn halved(mut self) -> Self {
        self.live /= 2;
        self.numeric.bytes /= 2;
        self
    }

    /// One explicit budget for both, the process's storage policy.
    pub fn explicit(bytes: usize) -> Self {
        Self {
            live: bytes,
            numeric: ferric_core::memory::BudgetResolution {
                bytes,
                source: ferric_core::memory::BudgetSource::Explicit,
            },
            storage: jk_storage(),
        }
    }
}

/// The record of numerical choices names the fitted J/K route under this.
pub(crate) const RI_JK_ROUTE: &str = "ri-jk-route";
/// ... and the tensors of a range-separated hybrid's local route under this.
pub(crate) const RSH_RI_K_LOCAL: &str = "rsh-ri-k-local";
/// The fitted J/K record's text for Split-RI-J.
const SPLIT_J: &str = "J by Split-RI-J";

/// Build the (optional) DF-J and DF-K fitters for one non-RSH (ω = 0) SCF
/// setup, sharing a single [`PreparedBasis`] when `j_aux == k_aux`.
///
/// `rhf::solve_rhf` and `uhf::solve_uhf` each independently did
/// `bundled(aux)? -> PreparedBasis::new` once for J and once for K; when the
/// caller set the same aux name for both (the common case — one JK-fit
/// basis serving both J and K), that built two byte-identical
/// `PreparedBasis` instances. Neither [`DfJ`] nor [`DfK`] retains a reference
/// to the aux `PreparedBasis` after construction (both copy out only what
/// they need into their own `ThreeIndexSource`/metric fields — see their
/// struct docs), so building it once here and handing `&dfbs` to both
/// constructors is safe and changes nothing about either builder's state.
///
/// `j_aux`/`k_aux` are `None` exactly when the caller doesn't want that
/// builder (mirrors the existing per-solver `if let Some(aux_name) = ...`
/// gating) — returns `(None, None)` for `(None, None)`, and independently
/// gates each output on its own `Option`, so `(Some(aux), None)` still skips
/// building a DF-K fitter entirely (no wasted `PreparedBasis` when only one
/// side is requested).
///
/// `j_pair_thresh` is the Schwarz threshold for RI-J's pair-screened storage
/// (callers pass `[scf] integral_thresh`): a J-only source keeps just the AO
/// pairs whose rows can exceed it, see
/// [`PairScreen`](ferric_integrals::three_index_source::PairScreen). `<= 0`
/// keeps every pair. A source shared with DF-K is never screened.
///
/// `j_precision` is the RESOLVED [`RiJPrecision`] of the RI-J tensor and why
/// (`config.resolved_ri_j_precision()`); the builder's own
/// [`RiJ::precision`](crate::split_rij::RiJ::precision) says what was used
/// (f64 under `jk_storage = "split"`: Split-RI-J has no tensor).
/// What an SCF asks of its DF-K beyond the aux basis: the storage
/// precision (`config.ri_k_precision`, resolved) and the configured
/// contraction rotation (`[scf] gc_rotation`, unresolved) the pair-major
/// tensor follows through [`crate::direct_jk::GcRotate::resolve`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DfKRequest {
    pub precision: crate::df_k::RiKPrecision,
    pub gc_rotation: Option<crate::direct_jk::GcRotate>,
    /// `[scf] ri_k_local`: the pair-major local route's tolerance
    /// ([`crate::df_pair::local`]); `None` defers to the test override and
    /// `FERRIC_RI_K_LOCAL`, which default to off.
    pub ri_k_local: Option<f64>,
    /// `[scf] ri_k_local_aux`: K by nearby auxiliary fits
    /// ([`crate::df_k_nearby`]) at that tolerance, else
    /// `FERRIC_RI_K_LOCAL_AUX`, else off.
    pub ri_k_local_aux: Option<bool>,
    /// The run will ask this builder for response K too
    /// ([`crate::rhf::RhfConfig::builds_response_k`]).
    pub response: bool,
}

#[cfg(test)]
impl DfKRequest {
    /// A request at `precision` with every route option at its default.
    fn plain(precision: crate::df_k::RiKPrecision) -> Self {
        Self {
            precision,
            gc_rotation: None,
            ri_k_local: None,
            ri_k_local_aux: None,
            response: false,
        }
    }
}

/// The J route as the certificate words it.
fn j_route_text(j: &RiJ<'_>) -> String {
    match j {
        RiJ::Pair(_) => "J and K from the pair-major tensor".to_string(),
        RiJ::Split(_) => SPLIT_J.to_string(),
        RiJ::Stored(s) => format!("J from the {} tensor", s.precision()),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_df_jk<'a>(
    ctx: &'a ParallelContext,
    mol: &Molecule,
    op: Operator,
    prep: &PreparedBasis,
    j_aux: Option<&crate::FitBasis>,
    k_aux: Option<&crate::FitBasis>,
    budget: JkBudget,
    j_pair_thresh: f64,
    resolved: ResolvedRiJPrecision,
    k_request: DfKRequest,
) -> Result<(Option<RiJ<'a>>, Option<DfK<'a>>), FerricError> {
    let j_precision = resolved.precision;
    let mut out = build_df_jk_impl(
        ctx,
        mol,
        op,
        prep,
        (j_aux, k_aux),
        budget,
        j_pair_thresh,
        resolved,
        k_request,
    )?;
    // Every stored route (including a tensor shared with DF-K) gates its
    // device build on the SCF's site.
    if let Some(j) = out.0.as_mut().and_then(RiJ::as_stored_mut) {
        j.route_device_by(resolved.site);
    }
    note_df_k_built(out.1.is_some());
    if let Some(j) = out.0.as_ref() {
        ferric_core::memory::choices::record(RI_JK_ROUTE, j_route_text(j), budget.numeric);
    }
    if let (Some(j), Some(rl)) = (out.0.as_ref(), crate::runlog::log()) {
        rl.note(
            "ri_j_tensor",
            serde_json::json!({
                "aux": j_aux.map(crate::FitBasis::label),
                "precision_requested": j_precision.as_str(),
                "precision_source": resolved.source.as_str(),
                "precision": j.precision().as_str(),
            }),
        );
    }
    Ok(out)
}

// Test-only observable for "was a DF-K fitter constructed on THIS thread".
// Thread-local rather than a global atomic so parallel `cargo test` threads
// cannot see each other's builds; the SAD free-atom solves run inside their
// own single-thread rayon pool (`guess::run_serial_pool`), so they do not
// increment the caller's counter either. Used by `rhf::tests` to prove a pure
// functional never builds the DfK whose K it would discard.
#[cfg(test)]
thread_local! {
    pub(crate) static DF_K_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_df_k_built(built: bool) {
    if built {
        DF_K_BUILT.with(|c| c.set(c.get() + 1));
    }
}

#[cfg(not(test))]
#[inline(always)]
fn note_df_k_built(_built: bool) {}

#[allow(clippy::too_many_arguments)]
fn build_df_jk_impl<'a>(
    ctx: &'a ParallelContext,
    mol: &Molecule,
    op: Operator,
    prep: &PreparedBasis,
    (j_aux, k_aux): (Option<&crate::FitBasis>, Option<&crate::FitBasis>),
    budget: JkBudget,
    j_pair_thresh: f64,
    resolved: ResolvedRiJPrecision,
    k_request: DfKRequest,
) -> Result<(Option<RiJ<'a>>, Option<DfK<'a>>), FerricError> {
    let (j_precision, j_site) = (resolved.precision, resolved.site);
    let k_precision = k_request.precision;
    let ooc_budget = budget.live;
    let storage = budget.storage;
    if j_aux.is_none() && k_aux.is_none() {
        return Ok((None, None));
    }
    install_tier_drop_note();
    // Shared PreparedBasis only when both bases are set AND identical —
    // otherwise each requested side builds its own (still only once per
    // side, same as before).
    if let (Some(ja), Some(ka)) = (j_aux, k_aux) {
        if ja == ka {
            // Several ranks: the shared tensor is striped for DF-K, and
            // Split-RI-J runs on one rank only.
            if ctx.size > 1 {
                warn_split_bypassed(
                    storage,
                    "it runs on one rank only, and this run has several",
                );
            }
            let dfbs = ja.prepare(mol)?;
            // Same aux basis on both sides: build the raw (P|μν) tensor ONCE and
            // let both consumers share it. DfJ and DfK were each calling into
            // ThreeIndexSource independently, generating the identical ~95.6M
            // integrals twice (~600 ms per build at benzene/aug-cc-pVTZ).
            //
            // Order matters: DfK dresses from `&mut raw` and keeps only the
            // V^{-1/2}-dressed copy, so raw survives and is then MOVED into DfJ,
            // which does retain it (it applies V^{-1} every iteration).
            //
            // K by nearby auxiliary fits, when asked for: no shared
            // tensor, J by its own builder.
            if let Some(k) = nearby_k(ctx, op, (prep, &dfbs), j_pair_thresh, k_request)? {
                // A stored J tensor grows as N² and K's integrals as N: J keeps
                // it only while it takes half the budget at most, and is
                // built directly (Split-RI-J) beyond that.
                let df_j = j_only_builder(
                    ctx,
                    mol,
                    op,
                    (prep, &dfbs),
                    budget.halved(),
                    j_pair_thresh,
                    resolved,
                )?;
                let held = ri_j_resident_bytes(Some(&df_j));
                let left = budget_beside(ooc_budget, held);
                let mut numeric = budget.numeric;
                numeric.bytes = budget_beside(numeric.bytes, held);
                let df_k = DfK::from_nearby(k.with_budget(numeric), left);
                return Ok((Some(df_j), Some(df_k)));
            }
            // The pair-major tensor first, on any rank count (spread over the
            // ranks on several, `PairMajor::build_on`): the route, and with it
            // the RI-J precision it implies, must not depend on how many ranks
            // run.
            let metric =
                match pair_major_fitters(ctx, op, (prep, &dfbs), budget, j_pair_thresh, k_request)?
                {
                    PairRoute::Taken((df_j, df_k)) if !crate::df_j::dfj_f32_wanted(j_precision) => {
                        return Ok((Some(df_j), Some(df_k)));
                    }
                    // An f32 RI-J beside the pair tensor's K: the pair tensor's own
                    // J is f64, so J comes from the f32 aux-major tensor the
                    // request asks for, banded over the ranks as on the aux route
                    // (`pair_major_fitters`).
                    PairRoute::Taken((pair_j, df_k)) => {
                        drop(pair_j);
                        let left = ooc_budget.saturating_sub(df_k.resident_tensor_bytes());
                        let df_j = DfJ::new_for_jk_stored(
                            op,
                            (mol, prep, &dfbs),
                            (left, storage),
                            Some(ctx),
                            j_pair_thresh,
                            j_precision,
                            j_site,
                        );
                        // No collective inside, but the SCF's first J/K
                        // reduction follows: a rank whose RI-J set-up failed
                        // must not leave the others in it.
                        let df_j = agree_ok(ctx, df_j, RI_J_SET_UP)?;
                        return Ok((Some(RiJ::Stored(df_j)), Some(df_k)));
                    }
                    // What the declined attempt computed of DF-K's metric.
                    PairRoute::Declined(metric) => metric,
                };
            // The shared aux-major raw tensor is single-rank ONLY. Under MPI
            // the two sides need different extents — DfJ holds just its own
            // band `ctx.aux_band(naux)`, while DfK needs the FULL aux range
            // because dressing any band sums over all Q — so several ranks
            // share one distributed fill instead (below).
            if ctx.size <= 1 {
                use ferric_integrals::three_index_source::ThreeIndexSource;
                let naux = dfbs.nbasis();
                // Leave room for the packed dressed band DF-K will hold beside
                // the raw tensor (`DfK::packed_band_bytes`).
                let beside = DfK::packed_band_bytes(naux, prep.nbasis(), k_precision);
                let place = (ooc_budget, storage);
                let mut raw = if dress_first(op, (prep, &dfbs), place, beside, k_precision, true) {
                    DRESS_FIRST_TAKEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    ThreeIndexSource::build_dress_stream(op, mol, prep, &dfbs, ooc_budget)?
                        .with_storage(storage)
                } else {
                    let k_too = JkPlacement {
                        policy: storage,
                        dressed_for_k: true,
                        dressed_beside: beside,
                    };
                    ThreeIndexSource::build_for_jk_placed(
                        op,
                        mol,
                        (prep, &dfbs),
                        ooc_budget,
                        (0, naux),
                        k_too,
                    )?
                };
                let df_k = Some(DfK::from_full_raw_with_metric(
                    &mut raw,
                    &dfbs,
                    op,
                    ooc_budget,
                    Some(ctx),
                    k_precision,
                    metric,
                )?);
                // DF-K has its dressed copy now. J is Split-RI-J when asked,
                // or under `auto` when the numeric budget would not hold J's
                // tensor beside the dressed band: the raw tensor is then
                // freed here. Otherwise a raw tensor that live memory spilled
                // or recomputes becomes RI-J's f32 tensor by one streamed pass
                // when f32 is asked for and fits beside the dressed band, and
                // failing that J is Split-RI-J too, not a pass over the
                // integrals per build (an f32 request keeps its
                // values and pays for that pass).
                let mut split = split_j_for_shared_raw(op, (prep, &dfbs), budget, beside, resolved);
                let raw = if !split && storage == JkStorage::Auto {
                    match DfJ::from_streamed_source_f32(
                        raw,
                        op,
                        &dfbs,
                        ooc_budget,
                        rij_f32_beside(df_k.as_ref(), ooc_budget),
                        Some(ctx),
                        j_precision,
                    )? {
                        Ok(mut j) => {
                            j.screen_pairs(op, prep, j_pair_thresh);
                            let mut df_j = Some(RiJ::Stored(j));
                            yield_device_to_k(&mut df_j, &df_k);
                            return Ok((df_j, df_k));
                        }
                        Err(raw) => raw,
                    }
                } else {
                    raw
                };
                if !split
                    && storage == JkStorage::Auto
                    && !raw.is_resident()
                    && auto_may_split(op, (prep, &dfbs), resolved)
                {
                    note_auto_split(SplitReason::FreeMemory, budget);
                    split = true;
                }
                let mut df_j = Some(if split {
                    drop(raw);
                    RiJ::Split(Box::new(crate::split_rij::SplitRiJ::new(
                        op,
                        prep,
                        &dfbs,
                        j_pair_thresh,
                    )?))
                } else {
                    let mut j = DfJ::from_source_beside(
                        raw,
                        op,
                        &dfbs,
                        (ooc_budget, rij_f32_beside(df_k.as_ref(), ooc_budget)),
                        Some(ctx),
                        j_precision,
                    )?;
                    j.screen_pairs(op, prep, j_pair_thresh);
                    RiJ::Stored(j)
                });
                yield_device_to_k(&mut df_j, &df_k);
                return Ok((df_j, df_k));
            }
            // Several ranks: one fill spread over them gives each its raw
            // band for RI-J and its dressed band for DF-K
            // (`crate::df_aux_dist`); declined, each rank fills the whole
            // raw tensor below.
            let place = (ooc_budget, storage);
            if let Ok((df_k, raw)) =
                DfK::try_distributed_aux(ctx, op, (prep, &dfbs), place, k_precision, metric)?
            {
                let df_k = Some(df_k);
                let df_j = DfJ::from_source_beside(
                    raw,
                    op,
                    &dfbs,
                    (ooc_budget, rij_f32_beside(df_k.as_ref(), ooc_budget)),
                    Some(ctx),
                    j_precision,
                );
                // As above: agreed before the SCF's first J/K reduction.
                let mut df_j = agree_ok(ctx, df_j, RI_J_SET_UP)?;
                df_j.screen_pairs(op, prep, j_pair_thresh);
                if !crate::df_j::dfj_f32_wanted(j_precision) {
                    df_j.route_device_by(j_site);
                }
                let mut df_j = Some(RiJ::Stored(df_j));
                yield_device_to_k(&mut df_j, &df_k);
                return Ok((df_j, df_k));
            }
            let df_j = DfJ::new_for_jk_stored(
                op,
                (mol, prep, &dfbs),
                place,
                Some(ctx),
                j_pair_thresh,
                j_precision,
                j_site,
            );
            // Agreed before DF-K's set-up below, whose metric vote is a
            // collective.
            let df_j = Some(RiJ::Stored(agree_ok(ctx, df_j, RI_J_SET_UP)?));
            let df_k = Some(DfK::new_banded_stored(
                op,
                (prep, &dfbs),
                place,
                Some(ctx),
                k_precision,
            )?);
            return Ok((df_j, df_k));
        }
    }
    let how = (j_pair_thresh, resolved, k_precision);
    own_basis_fitters(ctx, op, (mol, prep), (j_aux, k_aux), budget, how)
}

/// RI-J and RI-K on their own bases, either one optional: no shared tensor.
fn own_basis_fitters<'a>(
    ctx: &'a ParallelContext,
    op: Operator,
    (mol, prep): (&Molecule, &PreparedBasis),
    (j_aux, k_aux): (Option<&crate::FitBasis>, Option<&crate::FitBasis>),
    budget: JkBudget,
    (j_pair_thresh, resolved, k_precision): (f64, ResolvedRiJPrecision, crate::df_k::RiKPrecision),
) -> Result<(Option<RiJ<'a>>, Option<DfK<'a>>), FerricError> {
    let mut df_j = if let Some(aux_name) = j_aux {
        let dfbs = aux_name.prepare(mol)?;
        Some(j_only_builder(
            ctx,
            mol,
            op,
            (prep, &dfbs),
            budget,
            j_pair_thresh,
            resolved,
        )?)
    } else {
        None
    };
    let df_k = k_aux
        .map(|k_aux| {
            // RI-J's tensor on its own aux basis stays resident for the whole
            // SCF: DF-K decides against what it leaves, so the pair cannot hold
            // more than the budget between them (with a pool, the pool already
            // says so).
            let left = budget_beside(budget.live, ri_j_resident_bytes(df_j.as_ref()));
            let dfbs = k_aux.prepare(mol)?;
            let place = (left, budget.storage);
            DfK::new_banded_stored(op, (prep, &dfbs), place, Some(ctx), k_precision)
        })
        .transpose()?;
    yield_device_to_k(&mut df_j, &df_k);
    Ok((df_j, df_k))
}

/// The nearby-aux K of a run that asks for one (`[scf] ri_k_local_aux`) and
/// can take it: one rank, the plain Coulomb operator, f64 storage, no planned
/// Newton step or stability check (their iterative solvers need one linear
/// operator, and this K picks its domains anew for every density). The
/// molecule's size and shape play no part. `None` leaves the other routes to
/// decide, `ri_k_local`'s included, and the driver says that the setting did
/// nothing.
fn nearby_k(
    ctx: &ParallelContext,
    op: Operator,
    (prep, dfbs): (&PreparedBasis, &PreparedBasis),
    thresh: f64,
    k: DfKRequest,
) -> Result<Option<crate::df_k_nearby::NearbyK>, FerricError> {
    // Every rank resolves the setting (the variables may differ between them):
    // one vote, so a bad value on one rank fails on all of them.
    let tol = ferric_core::rank_agree::agree_ok(
        ctx,
        crate::df_k_nearby::resolve_nearby_tol(k.ri_k_local_aux, k.ri_k_local),
        "nearby-aux RI-K tolerance",
    )?;
    let Some(tol) = tol else { return Ok(None) };
    if ctx.size > 1
        || k.response
        || op.kind != ferric_integrals::operator::OperatorKind::Coulomb
        || op.is_composite()
        || k.precision != crate::df_k::RiKPrecision::F64
    {
        return Ok(None);
    }
    let k = crate::df_k_nearby::NearbyK::new(op, prep, dfbs, thresh, tol, 0)?;
    Ok(Some(k.for_scf()))
}

/// The default shared RI-JK route: RI-J and DF-K on one pair-major dressed
/// tensor ([`crate::df_pair`]), or [`PairRoute::Declined`] (with the metric
/// work done so far) when the run keeps the aux-major tensors. An explicit
/// `jk_storage` names the aux-major tensors' placement, so only `auto` takes
/// the pair route; the rest of the gate is [`DfK::try_pair_major`], and no
/// part of it reads memory.
///
/// The pair tensor's J is f64 (two GEMVs over the f64 dressed tensor K
/// reads). An f32 RI-J (resolved before this choice by
/// [`resolve_ri_j_precision`](crate::df_j::resolve_ri_j_precision): a
/// named `"f32"`) still takes the route
/// for K, and the caller builds J from the f32 aux-major tensor it asks for
/// ([`DfJ::new_for_jk`]). Until 2026-11-28 an explicit f32 request took this
/// route and ran f64 J (commit e20f7f242).
///
/// Every rank count takes it alike: on several ranks of `ctx` the tensor is
/// spread over them ([`crate::df_pair::PairMajor::build_on`]) and J and K
/// sum the ranks' partials. Until 2026-11-28 only one rank took it, so the
/// same input ran f64 RI-J on one rank and the then default f32 aux-major RI-J on
/// several (water/cc-pVDZ RHF: 6.3e-7 Ha apart).
fn pair_major_fitters<'a>(
    ctx: &'a ParallelContext,
    op: Operator,
    (prep, dfbs): (&PreparedBasis, &PreparedBasis),
    budget: JkBudget,
    pair_thresh: f64,
    k: DfKRequest,
) -> Result<PairRoute<(RiJ<'a>, DfK<'a>)>, FerricError> {
    if budget.storage != JkStorage::Auto {
        return Ok(PairRoute::Declined(None));
    }
    Ok(
        match DfK::try_pair_major(
            ctx,
            op,
            (prep, dfbs),
            budget,
            pair_thresh,
            k.precision,
            k.gc_rotation,
        )? {
            PairRoute::Taken(tensor) if ctx.reduces() => {
                let df_j = RiJ::Pair(crate::df_pair::PairJ::new_on(tensor.clone(), ctx));
                // Every rank resolves the tolerance (FERRIC_RI_K_LOCAL may
                // differ between them): one vote before the first reduction.
                let df_k = ferric_core::rank_agree::agree_ok(
                    ctx,
                    DfK::from_pair_major(tensor, budget.live, Some(ctx))
                        .with_local_tol(k.ri_k_local),
                    "pair-major local RI-K tolerance",
                )?;
                PairRoute::Taken((df_j, df_k))
            }
            PairRoute::Taken(tensor) => {
                let df_j = RiJ::Pair(crate::df_pair::PairJ::new(tensor.clone()));
                let df_k =
                    DfK::from_pair_major(tensor, budget.live, None).with_local_tol(k.ri_k_local)?;
                PairRoute::Taken((df_j, df_k))
            }
            PairRoute::Declined(metric) => PairRoute::Declined(metric),
        },
    )
}

/// What a shared RI-JK set-up's f32 RI-J conversion counts beside it: the
/// DF-K band at its budget placement ([`budget_placed_band_bytes`]), sized in
/// the layout the request and the inputs determine
/// ([`DfK::nominal_band_bytes`]: square f64 only when forced, else packed at
/// the request or packed f64 after an out-of-range fallback), else nothing
/// without DF-K. It decides only whether RI-J holds an f32 tensor or reads the
/// same values from raw; the pool then charges the f32 tensor beside the band
/// actually held.
fn rij_f32_beside(df_k: Option<&DfK<'_>>, budget: usize) -> usize {
    df_k.map_or(0, |k| {
        budget_placed_band_bytes(k.nominal_band_bytes(), budget)
    })
}

/// A band of `band_bytes` counted at its budget placement: all of it when the
/// budget alone holds it, else 0 (spilled). Never the live
/// `DfK::resident_tensor_bytes`, which also reads the pool.
fn budget_placed_band_bytes(band_bytes: usize, budget: usize) -> usize {
    if band_bytes <= budget {
        band_bytes
    } else {
        0
    }
}

/// Dress-first RI-JK ([`ThreeIndexSource::dress_first_wanted`]) for a shared
/// raw tensor: its memory tiers would hold it, but not beside DF-K's dressed
/// band of `dressed` bytes, which fits alone. Raw is then recomputed in one
/// streamed pass to dress K (bitwise the resident dressing) and not held; J
/// takes RI-J's f32 tensor by a second streamed pass when that fits, else
/// Split-RI-J. The run this reroutes held raw and spilled the dressed band,
/// re-reading it every iteration.
///
/// `auto` and `split` only (the others name raw's placement), a DF-K that
/// dresses a streamed raw into its packed f64 band
/// ([`DfK::dresses_streamed_raw_packed`]), and, when RI-J shares the raw
/// tensor (`shared_with_j`: the shared route, single rank), an operator and
/// bases Split-RI-J supports (so J never falls back to recomputing raw every
/// pass). A raw tensor only DF-K reads (an RSH fitter) has no J to place.
///
/// [`ThreeIndexSource::dress_first_wanted`]: ferric_integrals::three_index_source::ThreeIndexSource::dress_first_wanted
fn dress_first(
    op: Operator,
    (prep, dfbs): (&PreparedBasis, &PreparedBasis),
    (budget, storage): (usize, JkStorage),
    dressed: usize,
    k_precision: crate::df_k::RiKPrecision,
    shared_with_j: bool,
) -> bool {
    use ferric_integrals::three_index_source::ThreeIndexSource;
    let (nao, naux) = (prep.nbasis(), dfbs.nbasis());
    let taken = matches!(storage, JkStorage::Auto | JkStorage::Split)
        && DfK::dresses_streamed_raw_packed(k_precision, nao)
        && ThreeIndexSource::dress_first_wanted(nao, naux, budget, dressed)
        && (!shared_with_j || crate::split_rij::SplitRiJ::supports(op, prep, dfbs));
    if taken {
        let packed = naux * packed_len(nao) * 8;
        eprintln!(
            "[jk_storage] {storage}: the raw 3-index tensor ({:.2} GB packed) and DF-K's dressed \
             band ({:.2} GB) do not fit the memory budget ({:.2} GB) together; raw is \
             recomputed once to dress K and not held",
            packed as f64 / 1e9,
            dressed as f64 / 1e9,
            budget as f64 / 1e9,
        );
    }
    taken
}

static DRESS_FIRST_TAKEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many shared RI-JK setups in this process took the dress-first route
/// ([`dress_first`]). Test hook.
#[doc(hidden)]
pub fn dress_first_count_for_test() -> usize {
    DRESS_FIRST_TAKEN.load(std::sync::atomic::Ordering::SeqCst)
}

/// `jk_storage = "split"` asked for, but J is built from a stored tensor:
/// say why, once per process. No-op for every other policy.
fn warn_split_bypassed(storage: JkStorage, why: &str) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if storage == JkStorage::Split && !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "[ferric] warning: jk_storage = \"split\" not used for RI-J: {why}; \
             the RI-J tensor is stored as under \"auto\""
        );
    }
}

/// May `auto` build J by Split-RI-J when memory does not hold the tensor? Not
/// for an f32 request, which keeps the f32 values from any tier (Split-RI-J is
/// f64, and memory never changes the precision), nor for an operator or bases
/// Split-RI-J does not support.
fn auto_may_split(
    op: Operator,
    (prep, dfbs): (&PreparedBasis, &PreparedBasis),
    resolved: ResolvedRiJPrecision,
) -> bool {
    !crate::df_j::dfj_f32_wanted(resolved.precision)
        && crate::split_rij::SplitRiJ::supports(op, prep, dfbs)
}

/// The RI-J builder when J has its own tensor (no DF-K sharing it).
///
/// Split-RI-J for `jk_storage = "split"`, and under `auto` when no memory tier
/// holds the tensor ([`DfJ::stored_fits`]), single rank, where
/// [`auto_may_split`]. The numeric budget decides; free memory only when it
/// does not hold what the budget does, which is printed and recorded as a
/// change. Measured on danuglipron PBE/def2-SVP: Split-RI-J 81 s against
/// 584 s recomputing and 600 s spilling the tensor (46 s held in memory).
/// Otherwise the stored [`DfJ`], which picks its own tier.
fn j_only_builder<'a>(
    ctx: &'a ParallelContext,
    mol: &Molecule,
    op: Operator,
    (prep, dfbs): (&PreparedBasis, &PreparedBasis),
    budget: JkBudget,
    j_pair_thresh: f64,
    resolved: ResolvedRiJPrecision,
) -> Result<RiJ<'a>, FerricError> {
    let (j_precision, j_site) = (resolved.precision, resolved.site);
    use crate::split_rij::SplitRiJ;
    let single = ctx.size <= 1;
    match budget.storage {
        // Single rank only: it does not stripe the aux band.
        JkStorage::Split if !single => {
            warn_split_bypassed(
                budget.storage,
                "it runs on one rank only, and this run has several",
            );
        }
        JkStorage::Split => {
            return Ok(RiJ::Split(Box::new(SplitRiJ::new(
                op,
                prep,
                dfbs,
                j_pair_thresh,
            )?)));
        }
        JkStorage::Auto if single && auto_may_split(op, (prep, dfbs), resolved) => {
            let v = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
            let free = ferric_core::memory::pool::global_available_bytes().unwrap_or(usize::MAX);
            let [by_budget, now] = DfJ::stored_fits(
                op,
                (prep, dfbs),
                [(budget.numeric.bytes, usize::MAX), (budget.live, free)],
                Some((j_pair_thresh, j_site, &v)),
            );
            if !(by_budget && now) {
                let why = if by_budget {
                    SplitReason::FreeMemory
                } else {
                    SplitReason::Budget
                };
                note_auto_split(why, budget);
                return Ok(RiJ::Split(Box::new(SplitRiJ::with_metric(
                    op,
                    prep,
                    dfbs,
                    v,
                    j_pair_thresh,
                )?)));
            }
        }
        _ => {}
    }
    let df_j = DfJ::new_for_jk_stored(
        op,
        (mol, prep, dfbs),
        (budget.live, budget.storage),
        Some(ctx),
        j_pair_thresh,
        j_precision,
        j_site,
    );
    // As on the shared routes: agreed before the SCF's first J reduction.
    Ok(RiJ::Stored(agree_ok(ctx, df_j, RI_J_SET_UP)?))
}

/// Shared J/K raw tensor (single rank): J by Split-RI-J for `"split"`, or
/// under `auto` when the numeric budget would not hold J's tensor beside
/// DF-K's dressed band of `dressed` bytes (a band it does not hold is spilled
/// and counts nothing) and [`auto_may_split`].
fn split_j_for_shared_raw(
    op: Operator,
    bases: (&PreparedBasis, &PreparedBasis),
    budget: JkBudget,
    dressed: usize,
    resolved: ResolvedRiJPrecision,
) -> bool {
    match budget.storage {
        JkStorage::Split => true,
        JkStorage::Auto if auto_may_split(op, bases, resolved) => {
            let numeric = budget.numeric.bytes;
            let left = budget_beside(numeric, budget_placed_band_bytes(dressed, numeric));
            let rooms = [(left, usize::MAX)];
            let [fits] = DfJ::stored_fits(op, bases, rooms, None);
            if !fits {
                note_auto_split(SplitReason::Budget, budget);
            }
            !fits
        }
        _ => false,
    }
}

/// What does not hold the RI-J tensor `auto` replaces by Split-RI-J.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitReason {
    /// The numeric budget: the same choice on every machine.
    Budget,
    /// The memory free now, under a budget that would hold it.
    FreeMemory,
}

/// `auto` chose Split-RI-J for an f64 tensor memory does not hold (the same
/// RI-J at the same precision): say so once per build (stderr and the run log).
///
/// A free-atom SCF of the MINAO guess ([`crate::runlog::in_sub_solve`]) makes
/// its own choice for its own tensor, and records it as
/// `guess_ri_j_auto_split`, as its iterations are `guess_scf_iter`: a reader
/// of `ri_j_auto_split` sees only the decision of the SCF whose answer the
/// run reports. Since free-atom raw tensors are admitted against the pool's
/// free bytes (8eb6856e9), a tiny budget spills them and their SCFs take
/// Split-RI-J instead of failing, so both are logged in one run.
///
/// A switch forced by free memory is also recorded on the J/K route
/// ([`ferric_core::memory::choices`], the certificate): as a change, or in a
/// pool of the set budget as a budget too small.
fn note_auto_split(why: SplitReason, budget: JkBudget) {
    let guess = crate::runlog::in_sub_solve();
    let reason = match why {
        SplitReason::Budget => "the RI-J tensor does not fit the memory budget",
        SplitReason::FreeMemory => "the RI-J tensor does not fit the free memory",
    };
    eprintln!(
        "[jk_storage] auto{}: {reason}; J by Split-RI-J (f64, recomputed in contracted form \
         each build, no stored J tensor)",
        if guess { " (free-atom guess SCF)" } else { "" }
    );
    if why == SplitReason::FreeMemory && !guess {
        ferric_core::memory::choices::record_short(
            RI_JK_ROUTE,
            SPLIT_J,
            budget.numeric,
            "the integrals of a stored RI-J tensor",
        );
    }
    if let Some(rl) = crate::runlog::log() {
        rl.note(
            if guess {
                "guess_ri_j_auto_split"
            } else {
                "ri_j_auto_split"
            },
            serde_json::json!({ "reason": reason }),
        );
    }
}

/// RI-J is built before DF-K every iteration, so under `gpu = on` its device
/// upload would take the pool first. Tell it how much DF-K will want.
#[cfg(feature = "gpu")]
fn yield_device_to_k(df_j: &mut Option<RiJ<'_>>, df_k: &Option<DfK<'_>>) {
    if let (Some(j), Some(k)) = (df_j.as_mut().and_then(RiJ::as_stored_mut), df_k.as_ref()) {
        j.reserve_device_for_k(k.device_footprint_bytes());
    }
}

#[cfg(not(feature = "gpu"))]
fn yield_device_to_k(_df_j: &mut Option<RiJ<'_>>, _df_k: &Option<DfK<'_>>) {}

/// How a range-separated functional's short-range (erfc) exchange is built
/// ([`crate::rhf::RhfConfig::rsh_sr_exchange`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RshSrExchange {
    /// The SR/LR density-fitted pair (`build_rsh_dfk_pair`).
    #[default]
    Fitted,
    /// SR exactly with LinK each iteration, LR fitted (`build_rsh_lr_dfk`).
    Link,
}

impl RshSrExchange {
    /// `"fitted"` or `"link"` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self, FerricError> {
        match s.to_ascii_lowercase().as_str() {
            "fitted" => Ok(Self::Fitted),
            "link" => Ok(Self::Link),
            other => Err(FerricError::General(format!(
                "rsh_sr_exchange = {other:?}: expected \"fitted\" or \"link\""
            ))),
        }
    }
}

/// What an SCF asks of its range-separated fitters ([`build_rsh_dfk_pair`]).
/// A bare [`RiKPrecision`](crate::df_k::RiKPrecision) converts to the
/// aux-major route at that storage precision.
#[derive(Clone, Copy, Debug)]
pub struct RshKRequest {
    /// The storage precision (`config.ri_k_precision`, resolved).
    pub precision: crate::df_k::RiKPrecision,
    /// The local exchange route on pair-major tensors, with the tolerance in
    /// Hartree each fitter's builds are held to ([`Self::local_share`]);
    /// `None` keeps the aux-major tensors.
    pub local: Option<f64>,
    /// Schwarz threshold of the pair-major tensor's pair screen
    /// (`[scf] integral_thresh`). Read only with `local`.
    pub pair_thresh: f64,
    /// `[scf] gc_rotation`, unresolved. Read only with `local`.
    pub gc_rotation: Option<crate::direct_jk::GcRotate>,
    /// `RhfConfig::three_index_budget_bytes`, 0 when unset: the budget the
    /// local route is chosen from (`JkBudget::new`). Read only with `local`.
    pub config_budget: usize,
    /// Where the raw tensors are kept (`RhfConfig::storage`).
    pub storage: JkStorage,
}

impl RshKRequest {
    /// Each fitter's tolerance when the whole range-separated exchange is
    /// held to `tol` (`[scf] ri_k_local`): the exchange energy is
    /// `c_sr E[erfc] + c_lr E[erf]`, so holding both builds to
    /// `tol / (|c_sr| + |c_lr|)` bounds its error by `tol`. Never looser than
    /// `tol` itself.
    pub fn local_share(tol: f64, (c_sr, c_lr): (f64, f64)) -> f64 {
        tol / (c_sr.abs() + c_lr.abs()).max(1.0)
    }

    /// The request with its local tolerance checked
    /// ([`crate::df_pair::local::check_tol`]) before any route is picked, so
    /// a bad value fails whichever route (pair-major, aux-major, the memory
    /// or MPI fallback) would have taken it.
    fn validated(self) -> Result<Self, FerricError> {
        if let Some(t) = self.local {
            crate::df_pair::local::check_tol(t)
                .map_err(|e| FerricError::General(format!("[scf] {e}")))?;
        }
        Ok(self)
    }
}

impl From<crate::df_k::RiKPrecision> for RshKRequest {
    fn from(precision: crate::df_k::RiKPrecision) -> Self {
        Self {
            precision,
            local: None,
            pair_thresh: 0.0,
            gc_rotation: None,
            config_budget: 0,
            storage: jk_storage(),
        }
    }
}

/// The long-range (erf) [`DfK`] fitter alone, for
/// [`RshSrExchange::Link`]: the short-range part is built exactly, so only
/// this band is held (against the whole budget).
pub fn build_rsh_lr_dfk<'a>(
    ctx: &'a ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    aux: &crate::FitBasis,
    omega: f64,
    ooc_budget: usize,
    request: impl Into<RshKRequest>,
) -> Result<DfK<'a>, FerricError> {
    install_tier_drop_note();
    let dfbs_prep = aux.prepare(mol)?;
    rsh_fitter(
        ctx,
        mol,
        (prep, &dfbs_prep),
        Operator::erf(omega),
        (ooc_budget, None),
        request.into().validated()?,
    )
}

/// The short-range (erfc) [`DfK`] fitter alone, for
/// [`crate::rsh_lr::RshLrExchange::Cosx`]: the long-range part is built by
/// COSX, so only this band is held (against the whole budget).
pub fn build_rsh_sr_dfk<'a>(
    ctx: &'a ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    aux: &crate::FitBasis,
    omega: f64,
    ooc_budget: usize,
    request: impl Into<RshKRequest>,
) -> Result<DfK<'a>, FerricError> {
    install_tier_drop_note();
    let dfbs_prep = aux.prepare(mol)?;
    rsh_fitter(
        ctx,
        mol,
        (prep, &dfbs_prep),
        Operator::erfc(omega),
        (ooc_budget, None),
        request.into().validated()?,
    )
}

/// Build the geometry-only SR/LR [`DfK`] fitter pair for a range-separated
/// hybrid: `(K[erfc(ω)], K[erf(ω)])`. Called once before the SCF loop; only
/// the D-dependent contraction (see `subtract_rsh_exchange`) runs per
/// iteration. `aux` is the route's pair basis (see `rsh_pair_aux`).
pub fn build_rsh_dfk_pair<'a>(
    ctx: &'a ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    aux: &crate::FitBasis,
    omega: f64,
    ooc_budget: usize,
    request: impl Into<RshKRequest>,
) -> Result<(DfK<'a>, DfK<'a>), FerricError> {
    let request = request.into().validated()?;
    install_tier_drop_note();
    let dfbs_prep = aux.prepare(mol)?;
    let bases = (prep, &dfbs_prep);
    let short = local_pair_short(ctx, bases, omega, ooc_budget, request)?;
    let (sr_op, lr_op) = (Operator::erfc(omega), Operator::erf(omega));
    let sr = rsh_fitter(ctx, mol, bases, sr_op, (ooc_budget, short), request)?;
    // The SR band stays resident for the whole SCF, so the LR fitter is built
    // against what it leaves: the pair never holds more than the budget
    // between them. With a pool the pool already says so for the tiers it
    // gates, but the LR raw tensor's placement and the dress-first choice
    // read the budget, and against the full budget the LR band was spilled
    // (C24/def2-SVP CAM-B3LYP: both bands on disk, 417 s of Fock assembly).
    let lr_budget = budget_beside(ooc_budget, sr.resident_tensor_bytes());
    let lr = rsh_fitter(ctx, mol, bases, lr_op, (lr_budget, short), request)?;
    Ok((sr, lr))
}

/// Why memory does not hold the two pair-major tensors of the local route
/// together, `None` when it does or no local route was asked for. A pair-major
/// tensor holds both triangles, so with only one half held whole the other
/// would be built against what is left: both are then kept in bands
/// ([`crate::df_pair::PairPlan::band`]), the same K at the same truncation.
/// On several ranks each holds its share of the rows, and one short rank puts
/// every rank's tensors in bands. A collective.
fn local_pair_short(
    ctx: &ParallelContext,
    bases: (&PreparedBasis, &PreparedBasis),
    omega: f64,
    budget: usize,
    request: RshKRequest,
) -> Result<Option<crate::df_pair::Short>, FerricError> {
    use crate::df_pair::Short;
    if request.local.is_none() {
        return Ok(None);
    }
    let bytes = |op| DfK::pair_major_bytes(op, bases, request.pair_thresh, request.gc_rotation);
    let both = bytes(Operator::erfc(omega))
        .and_then(|sr| Ok(sr.saturating_add(bytes(Operator::erf(omega))?)));
    let what = "range-separated local RI-K: the two tensors' size";
    let need = ferric_core::rank_agree::agree_ok(ctx, both, what)?.div_ceil(ctx.size.max(1));
    let room = ferric_core::memory::pool::global().map_or(usize::MAX, |p| p.available_bytes());
    let numeric = JkBudget::new(budget, request.config_budget, request.storage).numeric;
    let short = if need > numeric.bytes {
        Some(Short::Budget(need))
    } else if need > budget.min(room) {
        Some(Short::Memory(need))
    } else {
        None
    };
    let all_hold = ctx.all_true(short.is_none(), "range-separated local RI-K: memory");
    Ok(if all_hold {
        None
    } else {
        short.or(Some(Short::OtherRank))
    })
}

/// One fitter of the RSH pair ([`build_rsh_dfk_pair`]): the raw tensor placed
/// beside the band it is dressed into ([`DfK::new_banded_with_precision`]),
/// or, when raw and band do not fit `budget` together but the band and the
/// dressing's stream do, raw recomputed in one streamed pass to dress the
/// band and never held ([`dress_first`]; bitwise the resident dressing). With
/// the local route asked for, its pair-major tensor instead: whole when it
/// fits and `short` is `None`, else in bands.
fn rsh_fitter<'a>(
    ctx: &'a ParallelContext,
    mol: &Molecule,
    (prep, dfbs): (&PreparedBasis, &PreparedBasis),
    op: Operator,
    (budget, short): (usize, Option<crate::df_pair::Short>),
    request: RshKRequest,
) -> Result<DfK<'a>, FerricError> {
    use ferric_integrals::three_index_source::ThreeIndexSource;
    let k_precision = request.precision;
    if request.local.is_some() {
        let route = JkBudget::new(budget, request.config_budget, request.storage);
        // Two banded tensors have half the budget each.
        let route = if short.is_some() {
            route.halved()
        } else {
            route
        };
        let tensor = DfK::try_pair_major_attenuated(
            ctx,
            op,
            (prep, dfbs),
            route,
            request.pair_thresh,
            k_precision,
            (request.gc_rotation, short),
        )?;
        if let Some((tensor, route)) = tensor {
            return DfK::from_pair_major(tensor, budget, ctx.reduces().then_some(ctx))
                .with_metric_route(route)
                .with_local_tol(request.local);
        }
    }
    let (p0, p1) = ctx.aux_band(dfbs.nbasis());
    let beside = DfK::packed_band_bytes(p1 - p0, prep.nbasis(), k_precision);
    let place = (budget, request.storage);
    if !dress_first(op, (prep, dfbs), place, beside, k_precision, false) {
        return DfK::new_banded_stored(op, (prep, dfbs), place, Some(ctx), k_precision);
    }
    RSH_DRESS_FIRST_TAKEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let mut raw = ThreeIndexSource::build_dress_stream(op, mol, prep, dfbs, budget)?
        .with_storage(request.storage);
    DfK::from_full_raw_with_precision(&mut raw, prep, dfbs, op, budget, Some(ctx), k_precision)
}

static RSH_DRESS_FIRST_TAKEN: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// How many RSH fitters in this process were dressed first ([`rsh_fitter`]).
/// Test hook.
#[doc(hidden)]
pub fn rsh_dress_first_count_for_test() -> usize {
    RSH_DRESS_FIRST_TAKEN.load(std::sync::atomic::Ordering::SeqCst)
}

/// Write every 3-index storage tier drop (a band spilled beside what is
/// resident, a raw tensor no memory tier holds) to the run log as a
/// `three_index_tier_drop` note, besides the stderr line. Installed once per
/// process, by the first DF fitter set-up.
fn install_tier_drop_note() {
    ferric_integrals::three_index_source::set_tier_drop_hook(|d| {
        if let Some(rl) = crate::runlog::log() {
            rl.note(
                "three_index_tier_drop",
                serde_json::json!({
                    "tensor": d.tensor,
                    "tier": d.tier,
                    "bytes": d.bytes,
                    "budget_bytes": d.budget_bytes,
                    "reason": d.reason,
                }),
            );
        }
    });
}

/// The budget a second resident fitter is built against (DF-K beside RI-J's
/// tensor, the RSH LR fitter beside the SR band): `budget` less what the first
/// keeps resident. At least one byte, so a fully spent budget still
/// selects the smallest (blocked) tiers rather than meaning "unset".
fn budget_beside(budget: usize, resident: usize) -> usize {
    budget.saturating_sub(resident).max(1)
}

/// Bytes RI-J's stored tensor keeps resident (0 for Split-RI-J, the pair
/// tensor, or a spilled / recomputed source).
fn ri_j_resident_bytes(df_j: Option<&RiJ<'_>>) -> usize {
    match df_j {
        Some(RiJ::Stored(j)) => j.resident_tensor_bytes(),
        _ => 0,
    }
}

/// Contract the RSH exchange for one density and fold it into F in place:
/// `F −= scale · (c_sr·K_SR(D) + c_lr·K_LR(D))`.
///
/// `scale` is 0.5 for the closed-shell restricted convention (F = H + J −
/// ½·K_total over the total density) and 1.0 for per-spin Focks (UHF/ROHF).
/// `f += (−scale)·K_total` is bit-identical to the former per-solver
/// `f −= &k_total` / scaled-assign paths: scaling by −1 is an exact sign flip
/// and by 0.5 an exact exponent shift, so no rounding is introduced. Only two
/// K-sized scratch matrices are live (allocated here, dropped on return) —
/// never a retained k_total clone.
///
/// Say which pluggable builder (if any) the caller should construct for
/// `config.k_builder` (already parsed at the frontend, by
/// [`KBuilderKind::parse`]).
///
/// Shared by `solve_rhf`, `solve_uhf` and `solve_rohf` so the DF-J/DF-K
/// precedence rule lives in ONE place. Before this existed only `solve_rhf`
/// read the field at all, so `k_builder = "link"` / `"cosx"` was silently
/// ignored for every open-shell run.
///
/// * `None` — no pluggable builder: the field is unset, is
///   [`KBuilderKind::Direct`], or is overridden by an active density-fitted
///   path (warned about, below).
/// * `Some(kind)` — construct that builder ([`KBuilderKind::Link`] or
///   [`KBuilderKind::Cosx`]).
///
/// The precedence rule (RIJCOSX):
///
/// * an active DF-K (`df_k_active`) always wins — a pluggable K would be
///   built and thrown away, so it is skipped WITH A WARNING (the frontends
///   refuse the pair before that, `scf_jk::defaults::refuse_builder_beside_k_fit`);
/// * an active DF-J alone skips nothing: J comes from `DfJ` and K from the
///   named builder. With `"cosx"` that is the RIJCOSX composite (Neese et
///   al. 2009; ORCA RIJCOSX, Psi4 `DFDIRJ+COSX`).
///
/// The IGNORED warning fires for every explicitly passed value the
/// density-fitted path overrides, `"direct"` included: an inert `"direct"`
/// is as invisible in the energy as an inert `"link"` (both equal the
/// default bitwise), so only the warning tells a caller the knob did nothing.
/// The one `"direct"` it does not fire for is DF-J alone with an ω = 0 exact
/// exchange the SCF consumes: K then comes from the direct
/// four-centre builder, so the request is honoured. See
/// [`k_builder_ignored_warning`].
///
/// `df_k_active` is [`JkRoute::k_own_route`]: a DF-K the route builds, the
/// SR/LR pair of a range-separated functional, or a requested fit dropped
/// because the functional uses no exact exchange. With `k_builder = "cosx"` the solvers
/// never build the ω = 0 DF-K in the first place (see
/// [`cosx_replaces_df_k`]). `df_k_present`, `need_k` (the functional consumes
/// exact exchange at all) and `omega` only pick the wording — see
/// [`exchange_route_when_df_active`].
pub(crate) fn resolve_k_builder(
    k_builder: Option<KBuilderKind>,
    df_k_active: bool,
    df_k_present: bool,
    need_k: bool,
    omega: f64,
) -> Option<KBuilderKind> {
    let kb = k_builder?;
    let pluggable = (kb != KBuilderKind::Direct).then_some(kb);
    if df_k_active {
        if let Some(msg) = k_builder_ignored_warning(kb, df_k_active, df_k_present, need_k, omega) {
            eprintln!("{msg}");
        }
        return None;
    }
    pluggable
}

/// The IGNORED warning [`resolve_k_builder`] prints for a validated `kb` that
/// an active density-fitted path overrides (the caller has already decided
/// `overridden`), or `None` when the request is in fact honoured.
///
/// `"link"` / `"cosx"` are never honoured once overridden. `"direct"` is
/// honoured exactly when exchange still comes from the direct four-centre
/// builder: no DF-K (active or dropped), an exact exchange the SCF consumes,
/// and ω = 0, i.e. DF-J alone next to HF or a global hybrid with
/// `df_k_aux = ""`. Everywhere else (DF-K active, a pure functional, a
/// range-separated one) `"direct"` names a builder that never runs.
///
/// Pure so the decision is testable without capturing stderr.
pub(crate) fn k_builder_ignored_warning(
    kb: KBuilderKind,
    df_k_active: bool,
    df_k_present: bool,
    need_k: bool,
    omega: f64,
) -> Option<String> {
    let direct_k_runs = !df_k_active && need_k && omega <= 0.0;
    if kb == KBuilderKind::Direct && direct_k_runs {
        return None;
    }
    if !need_k {
        // No exchange builder runs, density-fitted or not; a named df_k_aux
        // next to a pure functional builds no fitter.
        return Some(format!(
            "[ferric] warning: k_builder = \"{kb}\" is IGNORED because the functional uses no exact exchange"
        ));
    }
    Some(format!(
        "[ferric] warning: k_builder = \"{kb}\" is IGNORED because density-fitted J/K is active \
         (df_j_aux/df_k_aux name a fit); {}",
        exchange_route_when_df_active(df_k_present, need_k, omega)
    ))
}

/// RIJCOSX: does `k_builder = "cosx"` REPLACE the ω = 0 density-fitted
/// exchange (DF-K) for this run?
///
/// `k_consumed_w0` is whether the SCF consumes a plain (ω = 0) exact-exchange
/// matrix at all: Hartree–Fock and global hybrids yes; pure functionals (no
/// exact exchange) and range-separated hybrids (exchange from the SR/LR DF
/// fitters, which have no COSX form) no — those keep their existing routing
/// and warnings.
///
/// * `Ok(true)` — COSX supplies K: the solver must NOT build the ω = 0 DF-K
///   and takes J from DF-J if one is active, else from the four-centre
///   builder.
/// * `Ok(false)` — not a COSX run, or COSX does not apply to this exchange.
/// * `Err` — `k_builder = "cosx"` together with an EXPLICITLY NAMED `df_k_aux`
///   (a non-empty name): two exchange builders were requested for one K. A
///   hard error rather than a silent pick, per the config-honesty convention;
///   `df_k_aux = ""` (the exact sentinel) or unset are accepted.
pub(crate) fn cosx_replaces_df_k(
    k_builder: Option<KBuilderKind>,
    df_k_aux: Option<&AuxBasis>,
    k_consumed_w0: bool,
) -> Result<bool, FerricError> {
    if k_builder != Some(KBuilderKind::Cosx) || !k_consumed_w0 {
        return Ok(false);
    }
    if let Some(name) = df_k_aux.and_then(AuxBasis::fit) {
        return Err(FerricError::General(format!(
            "k_builder = \"cosx\" conflicts with df_k_aux = \"{name}\": both name a builder for the \
             same exchange matrix. COSX is the exchange builder of the RIJCOSX composite (DF-J for \
             Coulomb, COSX for exchange); leave df_k_aux unset (or \"\") with k_builder = \"cosx\", \
             or drop k_builder to use RI-K"
        )));
    }
    Ok(true)
}

/// Where exchange actually comes from when [`resolve_k_builder`] skips a
/// pluggable builder because density fitting is active.
///
/// Before this existed the warning said "the direct 4-centre builder" whenever
/// DF-K was absent, which was wrong for the two cases where `solve_rhf` drops
/// DF-K on purpose: a pure functional builds no K at all, and an RSH
/// functional contracts K from its SR/LR DF fitters (there is no four-centre
/// erf/erfc exchange path). Same wording as [`narrow_k_builder_to_supported`].
pub(crate) fn exchange_route_when_df_active(
    df_k_present: bool,
    need_k: bool,
    omega: f64,
) -> &'static str {
    if !need_k {
        "the functional uses no exact exchange"
    } else if omega > 0.0 {
        "exchange for a range-separated functional comes from the SR/LR density-fitted fitters"
    } else if df_k_present {
        "exchange comes from DF-K"
    } else {
        "exchange comes from the direct 4-centre builder"
    }
}

/// The COSX configuration every COSX build of an SCF runs with (the
/// iterations' builder and the final-grid pass): the kernel's contraction
/// rotation follows the SCF's recorded `[scf] gc_rotation` (recorded on
/// `bounds`, `GcSlot::mode`) unless `cosx_cfg.gc_rotation` fixes it.
/// Bounds that record no rotation leave the config as it is.
pub(crate) fn cosx_config_for_scf<B: crate::screening::Bound + ?Sized>(
    cosx_cfg: &crate::cosx_k::CosxConfig,
    bounds: &B,
) -> Result<crate::cosx_k::CosxConfig, FerricError> {
    let mut cfg = cosx_cfg.clone();
    if cfg.gc_rotation.is_none() {
        if let Some(b) = bounds.gc_bounds() {
            cfg.gc_rotation = Some(b.gc.mode()?);
        }
    }
    Ok(cfg)
}

/// Construct the pluggable exchange builder named by [`resolve_k_builder`].
///
/// Returns `Ok(None)` for `kind == None` so a caller can pass the resolver's
/// output straight through. The returned builder is built ONCE and reused for
/// every iteration (and, in the open-shell solvers, for BOTH spins):
///
/// * **LinK** — its `SignificantPairs` list is geometry-only, but its
///   `DensityPairs` list is DENSITY-DEPENDENT, so the caller MUST call
///   [`KBuilder::update_density`] with the density it is about to contract
///   before each `build`. For two spins that means a per-spin
///   `update_density(D_σ)` + `build(D_σ)` pair: the α and β densities have
///   different sparsity, and a list built from `D_α` (or from `D_α + D_β`)
///   can drop pairs that are significant for `D_β`. Building the list from the
///   total density would be a screening APPROXIMATION whose error is invisible
///   in the energy until it is not; per-spin lists are exact to the same
///   threshold the closed-shell path holds, at the cost of one extra (cheap)
///   list build per iteration. Correctness first — see
///   `tests/k_builder_open_shell.rs`.
/// * **COSX** — has NO density-dependent state (`update_density` is a no-op)
///   and its `S_num` overlap-fit factor is geometry-only, so ONE instance
///   serves both spins with no leaked state between builds. This is anchored
///   directly (`cosx_k_alpha_beta_independent_from_one_instance`).
///
/// The `link_bound` reference is the caller's own `SchwarzBounds`, kept alive
/// by the caller for the builder's lifetime.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pluggable_k<'a, B: crate::screening::Bound + Sync>(
    kind: Option<KBuilderKind>,
    ctx: &'a ParallelContext,
    mol: &'a Molecule,
    prep: &'a PreparedBasis,
    link_bound: &'a B,
    op: Operator,
    cosx_cfg: &crate::cosx_k::CosxConfig,
    integral_thresh: f64,
    ooc_budget: usize,
) -> Result<Option<Box<dyn KBuilder + 'a>>, FerricError> {
    match kind {
        Some(KBuilderKind::Link) => Ok(Some(Box::new(crate::link_k::LinkK::new(
            ctx,
            prep,
            link_bound,
            op,
            integral_thresh,
            ooc_budget,
        )) as Box<dyn KBuilder + 'a>)),
        Some(KBuilderKind::Cosx) => {
            // Seminumerical exchange is defined against the 1/r kernel only;
            // an attenuated (erf/erfc) or geminal operator has no COSX form
            // here. Refused rather than silently computing Coulomb exchange.
            if op != Operator::coulomb() || cosx_cfg.operator != Operator::coulomb() {
                return Err(FerricError::General(
                    "k_builder = \"cosx\" supports the Coulomb operator only".into(),
                ));
            }
            let cfg = cosx_config_for_scf(cosx_cfg, link_bound)?;
            let ck = crate::cosx_k::CosxK::new(ctx, mol, prep, cfg, ooc_budget)?;
            Ok(Some(Box::new(ck) as Box<dyn KBuilder + 'a>))
        }
        Some(KBuilderKind::Direct) | None => Ok(None),
    }
}

/// Narrow the resolved pluggable-K choice to the exchange shapes it can
/// actually serve, warning when it cannot.
///
/// A pluggable builder supplies ONE plain Coulomb-kernel K(D). Two exchange
/// shapes cannot consume that:
///
/// * **pure DFT** (`need_k == false`, k_mix all zero) — no exact exchange at
///   all, so any K built would be multiplied by zero and discarded;
/// * **RSH** (`omega > 0`) — exchange is `c_SR·K[erfc(ω)] + c_LR·K[erf(ω)]`,
///   contracted from the dedicated SR/LR `DfK` fitter pair. [`resolve_k_builder`]
///   already overrides a pluggable K there (the route marks the SR/LR pair
///   as density-fitted exchange); this second check keeps the warning for a
///   caller that reaches it otherwise, so an RSH run never skips the builder
///   silently.
pub(crate) fn narrow_k_builder_to_supported(
    kind: Option<KBuilderKind>,
    need_k: bool,
    omega: f64,
) -> Option<KBuilderKind> {
    let kind = kind?;
    let reason = if !need_k {
        "the functional uses no exact exchange"
    } else if omega > 0.0 {
        "exchange for a range-separated functional comes from the SR/LR density-fitted fitters"
    } else {
        return Some(kind);
    };
    eprintln!("[ferric] warning: k_builder = \"{kind}\" is IGNORED because {reason}");
    None
}

/// Build K_α and K_β from ONE pluggable builder instance, refreshing any
/// density-dependent state per spin.
///
/// The `update_density(D_σ)` immediately before `build(D_σ)` is what makes a
/// shared LinK instance correct across two spins (see [`build_pluggable_k`]);
/// it is a no-op for COSX. Returns the summed quartet count.
pub(crate) fn build_open_shell_pluggable_k(
    kb: &mut dyn KBuilder,
    d_a: &Array2<f64>,
    d_b: &Array2<f64>,
    k_a: &mut Array2<f64>,
    k_b: &mut Array2<f64>,
) -> Result<usize, FerricError> {
    kb.update_density(d_a);
    let mut q = kb.build(d_a, k_a)?;
    kb.update_density(d_b);
    q += kb.build(d_b, k_b)?;
    Ok(q)
}

/// Whether the pluggable-K route of any of the six SCF variants builds its
/// exchange from the density CHANGE ΔD on incremental iterations
/// ([`DeltaFock`]): only for a builder exact under it
/// ([`KBuilder::incremental_exact`]: LinK yes, COSX no), and then by the same gate as the closed-shell DirectJK incremental build
/// ([`crate::direct_jk::closed_shell_incremental_enabled`]: on unless the
/// requested convergence is tighter than the noise the ΔD screen leaves, and
/// `FERRIC_SCF_INCREMENTAL=0`/`1` forces it), for the open-shell solvers
/// too. The open-shell DirectJK increment stays opt-in for its own measured
/// reason (it does not pay there); the pluggable builders' screens are a
/// separate measurement.
pub(crate) fn pluggable_k_incremental_enabled(
    config: &crate::rhf::RhfConfig,
    builder: Option<&(dyn KBuilder + '_)>,
) -> bool {
    builder.is_some_and(KBuilder::incremental_exact)
        && crate::direct_jk::closed_shell_incremental_enabled(
            config.energy_conv,
            config.density_conv,
            config.integral_thresh,
        )
}

/// Incremental (ΔD) accumulation for a builder that is LINEAR in the density
/// but has no incremental mode of its own: the LinK exchange builder (COSX
/// is linear too, but not exact under ΔD at its default screens:
/// [`KBuilder::incremental_exact`]).
///
/// On an incremental iteration ([`crate::driver::incremental_iteration`]:
/// the shared schedule of the DirectJK path, with its periodic full rebuild)
/// each channel `s` gets `M_s += B(D_s − D_s,last)`; on a full iteration
/// `M_s = B(D_s)`. Exact by linearity; what changes is the screening: the
/// builders screen on `|ΔD|`, which falls as the SCF converges, so late
/// iterations evaluate less (same scheme and caveats as the DirectJK increment,
/// `RhfJk::new` in `rhf.rs`).
///
/// The running matrices live HERE, not in the solver's buffers, so a caller
/// keeps zeroing its buffers every iteration exactly as before and receives
/// `M_s` by `assign`. A full iteration builds into a zeroed scratch matrix
/// and copies it out, which is bit-for-bit the former direct build (both
/// pluggable builders overwrite their output), so a disabled or full
/// iteration reproduces the old route exactly.
///
/// Anything that changes the BUILDER rather than the density (the COSX grid
/// switch, a ROHF witness probe's from-scratch Fock) calls
/// [`Self::invalidate`]; the next build is then a full one.
#[derive(Debug, Default)]
pub(crate) struct DeltaFock {
    enabled: bool,
    /// The densities that produced `acc`, one per channel; `None` forces a
    /// full build.
    last: Option<Vec<Array2<f64>>>,
    /// The running `M_s`, one per channel.
    acc: Vec<Array2<f64>>,
}

impl DeltaFock {
    /// Whether this schedule ever builds from ΔD.
    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn new(enabled: bool) -> Self {
        DeltaFock {
            enabled,
            ..Default::default()
        }
    }

    /// Whether iteration `iter` builds from ΔD.
    pub(crate) fn incremental(&self, iter: usize) -> bool {
        crate::driver::incremental_iteration(self.enabled, self.last.is_some(), iter)
    }

    /// Force the next build to be a full one.
    pub(crate) fn invalidate(&mut self) {
        self.last = None;
    }

    /// `out[s] = M_s` after this iteration's update, for densities `ds`
    /// (one per channel, same order every call). `build(src, scratch)`
    /// contracts the builder with `src` into the ZEROED `scratch` and returns
    /// its work count; it is called once per channel. Returns the summed
    /// work count.
    pub(crate) fn build(
        &mut self,
        iter: usize,
        ds: &[&Array2<f64>],
        out: &mut [&mut Array2<f64>],
        mut build: impl FnMut(&Array2<f64>, &mut Array2<f64>) -> Result<usize, FerricError>,
    ) -> Result<usize, FerricError> {
        debug_assert_eq!(ds.len(), out.len());
        if !self.enabled {
            let mut q = 0;
            for (d, o) in ds.iter().zip(out.iter_mut()) {
                q += build(d, o)?;
            }
            return Ok(q);
        }
        let incremental = self.incremental(iter);
        let mut q = 0;
        let mut scratch = Array2::<f64>::zeros(ds[0].raw_dim());
        if !incremental {
            self.acc = ds.iter().map(|d| Array2::zeros(d.raw_dim())).collect();
        }
        for (s, (d, o)) in ds.iter().zip(out.iter_mut()).enumerate() {
            scratch.fill(0.0);
            if incremental {
                let last = &self
                    .last
                    .as_ref()
                    .expect("incremental implies a last density")[s];
                let delta = *d - last;
                q += build(&delta, &mut scratch)?;
                self.acc[s] += &scratch;
            } else {
                q += build(d, &mut scratch)?;
                self.acc[s].assign(&scratch);
            }
            o.assign(&self.acc[s]);
        }
        self.last = Some(ds.iter().map(|d| (*d).clone()).collect());
        Ok(q)
    }

    /// [`DeltaFock::build`] for a builder that makes all its matrices from
    /// the same source densities in one call (LinK's fused J+K walk: `[D]`
    /// gives `[J, K]`, `[D_α, D_β]` gives `[J, K_α, K_β]`): `out[s] = M_s`
    /// after this iteration's update. `build(src, scratch)` overwrites every
    /// scratch matrix from `src` (the densities, or their changes ΔD on an
    /// incremental iteration; the builder forms any sum itself, and a sum of
    /// changes is the change of the sum) and returns its work count. The
    /// running sums are this schedule's channels, one per output.
    pub(crate) fn build_fused(
        &mut self,
        iter: usize,
        ds: &[&Array2<f64>],
        out: &mut [&mut Array2<f64>],
        build: impl FnOnce(&[&Array2<f64>], &mut [&mut Array2<f64>]) -> Result<usize, FerricError>,
    ) -> Result<usize, FerricError> {
        if !self.enabled {
            return build(ds, out);
        }
        let incremental = self.incremental(iter);
        let mut scratch: Vec<Array2<f64>> =
            out.iter().map(|o| Array2::zeros(o.raw_dim())).collect();
        let q = {
            let mut refs: Vec<&mut Array2<f64>> = scratch.iter_mut().collect();
            if incremental {
                let last = self
                    .last
                    .as_ref()
                    .expect("incremental implies a last density");
                let deltas: Vec<Array2<f64>> = ds.iter().zip(last).map(|(d, l)| *d - l).collect();
                let delta_refs: Vec<&Array2<f64>> = deltas.iter().collect();
                build(&delta_refs, &mut refs)?
            } else {
                build(ds, &mut refs)?
            }
        };
        if incremental {
            for (a, s) in self.acc.iter_mut().zip(&scratch) {
                *a += s;
            }
        } else {
            self.acc = scratch;
        }
        for (o, a) in out.iter_mut().zip(&self.acc) {
            o.assign(a);
        }
        self.last = Some(ds.iter().map(|d| (*d).clone()).collect());
        Ok(q)
    }
}

/// The exact four-centre exchange of a range-separated functional,
/// `c_SR K[erfc(ω)] + c_LR K[erf(ω)]`, with neither band fitted
/// (`df_k_aux = AuxBasis::Off`). Built once per SCF by `driver::prepare`; the
/// Fock builds and the orbital-Hessian response both run it, so they cannot
/// disagree about the operator.
#[derive(Debug)]
pub struct ExactRsh {
    /// Screening bounds of `erfc(ω)`; `None` when `c_SR` is 0.
    pub(crate) sr: Option<crate::screening::SchwarzBounds>,
    /// Screening bounds of `erf(ω)`; `None` when `c_LR` is 0.
    pub(crate) lr: Option<crate::screening::SchwarzBounds>,
    /// `k_builder = "link"`: LinK builds the bands, else the direct builder.
    pub(crate) link: bool,
    pub(crate) thresh: f64,
    /// The resolved memory budget, which sizes the reduction bands.
    pub(crate) budget: usize,
    /// The direct builders' engines, kept between builds (SR, LR).
    pub(crate) state: std::cell::RefCell<[crate::direct_k::DirectKState; 2]>,
}

impl ExactRsh {
    /// `c_sr K[erfc](d) + c_lr K[erf](d)` of a symmetric density, and the
    /// shell quartets computed.
    pub(crate) fn exchange(
        &self,
        (ctx, prep): (&ParallelContext, &PreparedBasis),
        d: &Array2<f64>,
        (c_sr, c_lr): (f64, f64),
    ) -> Result<(Array2<f64>, usize), FerricError> {
        let mut total = Array2::<f64>::zeros(d.raw_dim());
        let mut quartets = 0;
        let mut state = self.state.borrow_mut();
        for ((c, bounds), kept) in [(c_sr, &self.sr), (c_lr, &self.lr)]
            .into_iter()
            .zip(state.iter_mut())
        {
            let Some(bounds) = bounds else { continue };
            let (k, q) = if self.link {
                exact_link_k(ctx, prep, bounds, bounds.op, (self.thresh, self.budget), d)?
            } else {
                let mut dk =
                    crate::direct_k::DirectK::new(ctx, prep, bounds, self.thresh, self.budget)
                        .with_state(std::mem::take(kept));
                let mut k = Array2::<f64>::zeros(d.raw_dim());
                let built = <crate::direct_k::DirectK as KBuilder>::build(&mut dk, d, &mut k);
                *kept = dk.into_state();
                (k, built?)
            };
            total.scaled_add(c, &k);
            quartets += q;
        }
        Ok((total, quartets))
    }
}

/// What the exact short-range build of [`subtract_rsh_exchange_sr_exact`]
/// runs on.
pub(crate) struct ExactSr<'r> {
    pub ctx: &'r ParallelContext,
    pub prep: &'r PreparedBasis,
    /// Screening bounds of `erfc(omega)` ([`crate::driver::ScfEnv::sr_exact`]).
    pub bounds: &'r crate::screening::SchwarzBounds,
    pub omega: f64,
    pub thresh: f64,
    /// The resolved memory budget, which sizes LinK's reduction band.
    pub budget: usize,
}

/// K[erfc(ω)] of a symmetric density, exactly, from LinK ([`exact_link_k`]),
/// and the number of shell quartets it computed.
pub(crate) fn exact_sr_k(
    sr: &ExactSr<'_>,
    d: &Array2<f64>,
) -> Result<(Array2<f64>, usize), FerricError> {
    exact_link_k(
        sr.ctx,
        sr.prep,
        sr.bounds,
        Operator::erfc(sr.omega),
        (sr.thresh, sr.budget),
        d,
    )
}

/// K[`op`] of a symmetric density, exactly, from LinK on `bounds` (built for
/// `op`), and the number of shell quartets it computed. `(thresh, budget)`
/// are the integral threshold and the memory budget.
///
/// LinK's significant-pair list is judged without the density, which holds
/// only for `max|D| <= 1`, so the build runs on `D / s` at `thresh / s` and is
/// scaled back (`s = max(1, max|D|)`; a total RHF density reaches ~2).
pub(crate) fn exact_link_k(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &crate::screening::SchwarzBounds,
    op: Operator,
    (thresh, budget): (f64, usize),
    d: &Array2<f64>,
) -> Result<(Array2<f64>, usize), FerricError> {
    use crate::fock::KBuilder;
    let s = d.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
    let bound = crate::screening::LinkBound::SchwarzRef(bounds);
    let mut link = crate::link_k::LinkK::new(ctx, prep, &bound, op, thresh / s, budget);
    let mut k = Array2::<f64>::zeros(d.raw_dim());
    let quartets = link.build(&(d / s), &mut k)?;
    k *= s;
    Ok((k, quartets))
}

/// [`subtract_rsh_exchange`] with the short-range part built exactly
/// ([`exact_sr_k`], from the density) and only the long-range part fitted
/// (`dfk_lr`, from the occupied orbitals when given, as there).
/// `(d, c_occ, occ_factor)` and `(c_sr, c_lr, scale)` mean what they do there.
/// Returns the shell quartets the short-range build computed.
pub(crate) fn subtract_rsh_exchange_sr_exact(
    sr: ExactSr<'_>,
    dfk_lr: &mut DfK,
    (d, c_occ, occ_factor): (&Array2<f64>, Option<&Array2<f64>>, f64),
    f: &mut Array2<f64>,
    (c_sr, c_lr, scale): (f64, f64, f64),
) -> Result<usize, FerricError> {
    let (k_sr, quartets) = exact_sr_k(&sr, d)?;
    f.scaled_add(-scale * c_sr, &k_sr);
    let mut k_lr = Array2::<f64>::zeros(d.raw_dim());
    let lr_scale = if let Some(c) = c_occ {
        dfk_lr.build_from_occ(c, &mut k_lr)?;
        scale * occ_factor
    } else {
        rsh_k_of_density(dfk_lr, d, &mut k_lr)?;
        scale
    };
    f.scaled_add(-lr_scale * c_lr, &k_lr);
    Ok(quartets)
}

/// K of a density with no orbital factor at hand (the guess iteration, a
/// smeared density) from one RSH fitter. A pair-major fitter goes through the
/// density's eigenfactor, the route the Coulomb fitter takes
/// ([`DfK::build_from_density_factor`]): its density path would unpack the
/// sparse tensor into dense blocks and run `naux · n³`, which on a 96-atom
/// chain made the first iteration two thirds of the whole run. The aux-major
/// fitter keeps its density path.
pub(crate) fn rsh_k_of_density(
    dfk: &mut DfK,
    d: &Array2<f64>,
    k: &mut Array2<f64>,
) -> Result<usize, FerricError> {
    if dfk.is_pair_major() {
        dfk.build_from_density_factor(d, k)
    } else {
        dfk.build(d, k)
    }
}

/// `c_occ`: when `Some`, the BARE occupied MO coefficients with
/// `D = occ_factor · c_occ·c_occᵀ`; both SR and LR exchange are then contracted
/// via the O(naux·n²·nocc) DF-K half-transform ([`KBuilder::build_from_occ`])
/// instead of the O(naux·n³) density path, and the linear factor `occ_factor` is
/// folded into the Fock scale (`build_from_occ` returns K for `c_occ·c_occᵀ`;
/// K is linear in D so K(D) = occ_factor·K(c_occ·c_occᵀ)). `occ_factor` is 2.0
/// for the closed-shell restricted density (`D = 2·C_occ·C_occᵀ`) and 1.0 for a
/// per-spin UHF/ROHF density (`D_σ = C_occ,σ·C_occ,σᵀ`). Applying the factor to
/// the Fock scale (an exact power-of-2) rather than pre-scaling C avoids a √2
/// rounding on the coefficients. `None` (guess iteration / smearing, where `D`
/// is not a plain `C·Cᵀ`) uses the density-based [`KBuilder::build`] with the
/// factor already baked into `d`. Both routes contract the same fitted B and
/// agree to the DF-K reassociation floor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn subtract_rsh_exchange(
    dfk_sr: &mut DfK,
    dfk_lr: &mut DfK,
    d: &Array2<f64>,
    c_occ: Option<&Array2<f64>>,
    occ_factor: f64,
    f: &mut Array2<f64>,
    c_sr: f64,
    c_lr: f64,
    scale: f64,
) -> Result<(), FerricError> {
    let n = f.nrows();
    let mut k_sr = Array2::<f64>::zeros((n, n));
    let mut k_lr = Array2::<f64>::zeros((n, n));
    // Effective Fock scale: the density path bakes the occupation factor into
    // `d`, so it uses `scale` directly; the occ path builds K for c_occ·c_occᵀ
    // and folds `occ_factor` in here (scale·occ_factor is exact for the 0.5 / 1.0
    // / 2.0 powers of two used by RHF/UHF/ROHF).
    let eff_scale = if let Some(c) = c_occ {
        dfk_sr.build_from_occ(c, &mut k_sr)?;
        dfk_lr.build_from_occ(c, &mut k_lr)?;
        scale * occ_factor
    } else {
        rsh_k_of_density(dfk_sr, d, &mut k_sr)?;
        rsh_k_of_density(dfk_lr, d, &mut k_lr)?;
        scale
    };
    // In-place: k_sr *= c_sr; k_sr += c_lr·k_lr; f −= eff_scale·k_sr. Same
    // element-wise association as `c_sr*&k_sr + c_lr*&k_lr` followed by
    // `f.scaled_add(-eff_scale, &k_total)` — no `k_total` temp.
    k_sr *= c_sr;
    k_sr.scaled_add(c_lr, &k_lr);
    f.scaled_add(-eff_scale, &k_sr);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `erfc + erf = 1/r`: with unit coefficients the exact pair is the
    /// Coulomb exchange, by the direct builder and by LinK, on a second build
    /// (kept engines) as on the first.
    #[test]
    fn the_exact_rsh_bands_add_up_to_the_coulomb_exchange() {
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\nw\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
            0,
            1,
        )
        .unwrap();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let ctx = ParallelContext::default();
        let bounds = |op| crate::screening::SchwarzBounds::compute(op, &prep).unwrap();
        let n = prep.nbasis();
        // Symmetric, indefinite, no structure.
        let d = Array2::from_shape_fn((n, n), |(i, j)| {
            ((i * j + i + j) as f64).sin() + if i == j { 1.0 } else { 0.0 }
        });
        let full_bounds = bounds(Operator::coulomb());
        let budget = 1usize << 30;
        let mut full = Array2::<f64>::zeros((n, n));
        <crate::direct_k::DirectK as KBuilder>::build(
            &mut crate::direct_k::DirectK::new(&ctx, &prep, &full_bounds, 1e-14, budget),
            &d,
            &mut full,
        )
        .unwrap();
        for link in [false, true] {
            let pair = ExactRsh {
                sr: Some(bounds(Operator::erfc(0.33))),
                lr: Some(bounds(Operator::erf(0.33))),
                link,
                thresh: 1e-14,
                budget,
                state: Default::default(),
            };
            for build in 0..2 {
                let (k, q) = pair.exchange((&ctx, &prep), &d, (1.0, 1.0)).unwrap();
                let err = (&k - &full).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                assert!(q > 0 && err < 1e-10, "link={link} build {build}: {err:e}");
                let (sr, _) = pair.exchange((&ctx, &prep), &d, (1.0, 0.0)).unwrap();
                assert!((&k - &sr).iter().any(|x| x.abs() > 1e-3), "no LR band");
            }
        }
    }

    /// The two halves' tolerances, weighted by the functional's exchange
    /// coefficients, add up to at most the requested one, and neither is ever
    /// looser than it.
    #[test]
    fn the_rsh_halves_share_one_tolerance() {
        // CAM-B3LYP, wB97X, HSE06, a weight above one, a negative one.
        for (sr, lr) in [
            (0.19, 0.65),
            (0.157706, 1.0),
            (0.25, 0.0),
            (0.0, 1.5),
            (-0.3, 1.0),
        ] {
            let share = RshKRequest::local_share(1e-5, (sr, lr));
            assert!(share <= 1e-5, "({sr}, {lr}): {share:e}");
            let total = (sr.abs() + lr.abs()) * share;
            assert!(total <= 1e-5 * (1.0 + 1e-15), "({sr}, {lr}): {total:e}");
        }
    }

    /// The band an f32 RI-J conversion counts beside it is placed by the
    /// budget alone: the same figure whether the live DF-K band stayed in core
    /// or was spilled (the live residency is not an input), the band when the
    /// budget holds it, else nothing.
    #[test]
    fn f32_conversion_counts_the_band_at_its_budget_placement() {
        let band = 1_000_000;
        assert_eq!(budget_placed_band_bytes(band, band), band);
        assert_eq!(budget_placed_band_bytes(band, 10 * band), band);
        assert_eq!(budget_placed_band_bytes(band, band - 1), 0);
        assert_eq!(budget_placed_band_bytes(0, 0), 0);
    }

    /// Dress first, at a budget where raw and DF-K's packed band do not fit
    /// together but the band and the dressing's stream do: DF-K holds just the
    /// packed f64 band, RI-J its f32 tensor, and both give bitwise the J and K
    /// of the resident route (ample budget). Exactness anchor of the route:
    /// at one BLAS thread nothing it changes may reach a bit.
    #[test]
    fn dress_first_is_bitwise_the_resident_route() {
        use crate::df_k::RiKPrecision;
        // Dress-first is a placement of the aux-major tensors.
        let _aux = crate::df_pair::override_pair_layout_for_test(false);
        use crate::fock::{JBuilder, KBuilder};
        use ferric_integrals::three_index_source::ThreeIndexSource;
        assert_eq!(
            std::env::var("OPENBLAS_NUM_THREADS").as_deref(),
            Ok("1"),
            "bit-identity holds at one BLAS thread; run with OPENBLAS_NUM_THREADS=1"
        );
        let path = format!(
            "{}/../../testdata/molecules/alkane_6.xyz",
            env!("CARGO_MANIFEST_DIR")
        );
        let mol = Molecule::load_xyz(&path).unwrap();
        let prep =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("def2-svp").unwrap()).unwrap();
        let aux = ferric_core::basis::bundled(DEFAULT_JK_AUX).unwrap();
        let (nao, naux) = (
            prep.nbasis(),
            PreparedBasis::new(&mol, &aux).unwrap().nbasis(),
        );
        let dressed = DfK::packed_band_bytes(naux, nao, RiKPrecision::F64);
        let stream = ThreeIndexSource::dress_stream_bytes_for(nao, naux);
        // Raw packed is the band's size: the route's budget band is
        // (dressed + stream, 2·dressed], reachable only when stream < dressed.
        assert!(
            stream < dressed,
            "fixture too small: stream {stream} vs band {dressed}"
        );
        let budget = dressed + stream + (dressed - stream) / 2;
        assert!(ThreeIndexSource::dress_first_wanted(
            nao, naux, budget, dressed
        ));
        let ctx = ParallelContext::default();
        let op = Operator::coulomb();
        let jk = crate::FitBasis::default_jk();
        let build = |budget: usize| {
            build_df_jk_impl(
                &ctx,
                &mol,
                op,
                &prep,
                (Some(&jk), Some(&jk)),
                JkBudget::explicit(budget),
                0.0,
                ResolvedRiJPrecision {
                    precision: RiJPrecision::F32,
                    source: crate::df_j::RiJPrecisionSource::Explicit,
                    site: ferric_core::gpu::DeviceSite::plain(nao),
                },
                DfKRequest::plain(RiKPrecision::F64),
            )
            .unwrap()
        };
        let taken = dress_first_count_for_test();
        let (j_ref, k_ref) = build(usize::MAX / 4);
        assert_eq!(
            dress_first_count_for_test(),
            taken,
            "ample budget took the route"
        );
        let (j_new, k_new) = build(budget);
        assert_eq!(dress_first_count_for_test(), taken + 1, "route not taken");
        let (mut j_ref, mut k_ref) = (j_ref.unwrap(), k_ref.unwrap());
        let (mut j_new, mut k_new) = (j_new.unwrap(), k_new.unwrap());
        assert!(k_new.is_packed(), "dressed band not held packed");
        assert_eq!(k_new.resident_tensor_bytes(), dressed);
        assert!(
            matches!(j_new, RiJ::Stored(_)),
            "J not from a stored tensor"
        );
        assert_eq!(j_new.precision(), RiJPrecision::F32);
        // A symmetric, non-idempotent density with mixed signs.
        let d = Array2::from_shape_fn((nao, nao), |(i, j)| {
            let (a, b) = (i.min(j) as f64, i.max(j) as f64);
            0.4 / (b - a + 1.0) - 0.03 * ((a + 2.0 * b) % 5.0)
        });
        let run_j = |j: &mut RiJ<'_>| {
            let mut out = Array2::zeros((nao, nao));
            j.build(&d, &mut out).unwrap();
            out
        };
        let run_k = |k: &mut DfK<'_>| {
            let mut out = Array2::zeros((nao, nao));
            k.build(&d, &mut out).unwrap();
            out
        };
        let bits = |a: &Array2<f64>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&run_k(&mut k_ref)),
            bits(&run_k(&mut k_new)),
            "K moved"
        );
        assert_eq!(
            bits(&run_j(&mut j_ref)),
            bits(&run_j(&mut j_new)),
            "J moved"
        );
    }

    /// Two concurrent set-ups with different storage settings each keep their
    /// own: one holds its raw tensor, the other recomputes it, and J is the
    /// same.
    #[test]
    fn concurrent_runs_keep_their_own_storage() {
        use crate::fock::JBuilder;
        let mol = ferric_testkit::molecules::water_xyz();
        let prep =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("6-31g").unwrap()).unwrap();
        let nao = prep.nbasis();
        let d = Array2::from_shape_fn((nao, nao), |(i, j)| 1.0 / (1.0 + i.abs_diff(j) as f64));
        let both = std::sync::Barrier::new(2);
        let run = |storage: JkStorage| {
            let ctx = ParallelContext::default();
            let jk = crate::FitBasis::default_jk();
            let budget = JkBudget {
                storage,
                ..JkBudget::explicit(1 << 30)
            };
            both.wait();
            let (j, _) = build_df_jk_impl(
                &ctx,
                &mol,
                Operator::coulomb(),
                &prep,
                (Some(&jk), None),
                budget,
                0.0,
                ResolvedRiJPrecision {
                    precision: RiJPrecision::F64,
                    source: crate::df_j::RiJPrecisionSource::Default,
                    site: ferric_core::gpu::DeviceSite::plain(nao),
                },
                DfKRequest::plain(crate::df_k::RiKPrecision::F64),
            )
            .unwrap();
            let mut j = j.unwrap();
            both.wait();
            let held = match &j {
                RiJ::Stored(s) => s.source().is_resident(),
                _ => panic!("{storage} names a stored tensor"),
            };
            let mut out = Array2::zeros((nao, nao));
            j.build(&d, &mut out).unwrap();
            (held, out)
        };
        let ((held, a), (recomputed, b)) = std::thread::scope(|s| {
            let other = s.spawn(|| run(JkStorage::Direct));
            let here = run(JkStorage::Memory);
            (here, other.join().unwrap())
        });
        assert!(held, "\"memory\" must hold its tensor");
        assert!(!recomputed, "\"direct\" must not hold its tensor");
        let worst = (&a - &b).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(worst < 1e-10, "J moved by {worst:e}");
    }

    /// Free memory that does not hold the fitted J/K tensors the budget does
    /// changes the algorithm, recorded as a change, and not the approximation:
    /// J by Split-RI-J (from a J-only tensor or an aux-major one shared with
    /// RI-K), or J and K from the pair-major tensor in bands, is the same RI-J
    /// and the same RI-K, to 1e-9 of the f64 tensors'. An f32 request, whatever named it, keeps the f32
    /// tensor's values.
    #[test]
    fn free_memory_changes_the_fitted_jk_algorithm_and_not_the_matrices() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use crate::fock::{JBuilder, KBuilder};
        use ferric_core::memory::{choices, pool, resolve_numeric_budget};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        assert_eq!(jk_storage(), JkStorage::Auto, "vacuous under a fixed tier");
        let mol = ferric_testkit::molecules::water_xyz();
        let prep =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("def2-svp").unwrap()).unwrap();
        let (ctx, op) = (ParallelContext::default(), Operator::coulomb());
        let jk = crate::FitBasis::default_jk();
        let nao = prep.nbasis();
        let naux = jk.prepare(&mol).unwrap().nbasis();
        // One byte per packed element: under the f32 tensor's four.
        let small = nao * (nao + 1) / 2 * naux;
        const ROOM: usize = 1 << 33;
        let d = Array2::from_shape_fn((nao, nao), |(i, j)| 1.0 / (1.0 + i.abs_diff(j) as f64));
        // J's route and stored precision, whether a change was recorded, J, K.
        let run = |(pair, with_k): (bool, bool), precision, capacity: usize| {
            let _layout = crate::df_pair::override_pair_layout_for_test(pair);
            pool::install_global(pool::MemoryPool::with_capacity_bytes(capacity));
            let budget = JkBudget {
                live: ROOM,
                numeric: resolve_numeric_budget(Some(ROOM)),
                storage: JkStorage::Auto,
            };
            let resolved = ResolvedRiJPrecision {
                precision,
                source: crate::df_j::RiJPrecisionSource::Default,
                site: ferric_core::gpu::DeviceSite::plain(nao),
            };
            let k_request = DfKRequest::plain(crate::df_k::RiKPrecision::F64);
            let aux = (Some(&jk), with_k.then_some(&jk));
            let (j, k) =
                build_df_jk_impl(&ctx, &mol, op, &prep, aux, budget, 0.0, resolved, k_request)
                    .unwrap();
            let mut j = j.unwrap();
            let (mut jm, mut km) = (Array2::zeros((nao, nao)), Array2::zeros((nao, nao)));
            j.build(&d, &mut jm).unwrap();
            if let Some(mut k) = k {
                k.build(&d, &mut km).unwrap();
            }
            let route = match j {
                RiJ::Pair(_) => "pair",
                RiJ::Split(_) => "split",
                RiJ::Stored(_) => "stored",
            };
            let changed = choices::snapshot()
                .iter()
                .any(|c| c.site == RI_JK_ROUTE && c.changed.is_some());
            pool::clear_global();
            ((route, j.precision(), changed), jm, km)
        };
        let max = |a: &Array2<f64>| a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        use RiJPrecision::{F32, F64};
        for case in [(false, false), (false, true), (true, true)] {
            let (got, j64, k64) = run(case, F64, ROOM);
            let held = if case.0 { "pair" } else { "stored" };
            assert_eq!(got, (held, F64, false), "{case:?}: with room");
            assert!(max(&j64) > 1.0, "vacuous J");
            assert_eq!(max(&k64) > 1e-2, case.1, "vacuous K");
            let (got, j, k) = run(case, F64, small);
            let short = if case.0 { "pair" } else { "split" };
            assert_eq!(got, (short, F64, true), "{case:?}");
            assert!(max(&(&j - &j64)) < 1e-9, "{case:?}: J");
            assert!(max(&(&k - &k64)) < 1e-9, "{case:?}: K");
        }
        for case in [(false, false), (false, true)] {
            let (_, j64, _) = run(case, F64, ROOM);
            let (got, j32, _) = run(case, F32, ROOM);
            assert_eq!(got, ("stored", F32, false), "{case:?}");
            assert!(max(&(&j32 - &j64)) > 1e-9, "vacuous: f32 rounds nothing");
            let (got, j, _) = run(case, F32, small);
            assert_eq!(got, ("stored", F32, false), "{case:?}: f32 when short");
            assert!(max(&(&j - &j32)) < 1e-11, "{case:?}: not the f32 values");
        }
    }

    /// RI-JK with and without the local route, free memory and the budget ample
    /// or short: the pair-major tensor, whole or in bands, with the same J and
    /// the same K (truncated by the local route, or missing the pairs a coarse
    /// screen drops), recorded as a change of route.
    ///
    /// MUTATION: plan with `PairMajor::plan_on` in `DfK::try_pair_major`, and
    /// decline on `None`: the short runs take the aux-major tensors, whose K is
    /// dense and unscreened (RED).
    #[test]
    fn short_memory_keeps_the_pair_screened_and_the_local_exchange() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use crate::fock::{JBuilder, KBuilder};
        use ferric_core::memory::{choices, pool, resolve_numeric_budget};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../testdata/molecules/alkane_6.xyz"
        );
        let mol = Molecule::load_xyz(path).unwrap();
        let set = ferric_core::basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &set).unwrap();
        let (ctx, op) = (ParallelContext::default(), Operator::coulomb());
        let jk = crate::FitBasis::default_jk();
        let (nao, naux) = (prep.nbasis(), jk.prepare(&mol).unwrap().nbasis());
        const ROOM: usize = 1 << 33;
        let small = nao * nao * naux;
        let c = Array2::from_shape_fn((nao, 20), |(i, j)| {
            let d = (i as f64 - (j * nao / 20) as f64).abs() / 6.0;
            (((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45) * (-d).exp()
        });
        let d = c.dot(&c.t());
        let run = |(tol, thresh): (Option<f64>, f64), numeric: usize, capacity: usize| {
            let _layout = crate::df_pair::override_pair_layout_for_test(true);
            pool::install_global(pool::MemoryPool::with_capacity_bytes(capacity));
            let budget = JkBudget {
                live: numeric,
                numeric: resolve_numeric_budget(Some(numeric)),
                storage: JkStorage::Auto,
            };
            let resolved = ResolvedRiJPrecision {
                precision: RiJPrecision::F64,
                source: crate::df_j::RiJPrecisionSource::Default,
                site: ferric_core::gpu::DeviceSite::plain(nao),
            };
            let mut request = DfKRequest::plain(crate::df_k::RiKPrecision::F64);
            request.ri_k_local = tol;
            let aux = (Some(&jk), Some(&jk));
            let (j, k) = build_df_jk_impl(
                &ctx, &mol, op, &prep, aux, budget, thresh, resolved, request,
            )
            .unwrap();
            let (mut j, mut k) = (j.unwrap(), k.unwrap());
            assert!(matches!(j, RiJ::Pair(_)) && k.is_pair_major());
            let (mut jm, mut km) = (Array2::zeros((nao, nao)), Array2::zeros((nao, nao)));
            j.build(&d, &mut jm).unwrap();
            k.build_from_occ(&c, &mut km).unwrap();
            let banded = choices::snapshot()
                .iter()
                .any(|c| c.site == RI_JK_ROUTE && c.chosen.contains("aux rows at a time"));
            pool::clear_global();
            (banded, jm, km)
        };
        let max = |a: &Array2<f64>, b: &Array2<f64>| {
            a.iter()
                .zip(b)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
        };
        // Each approximation, and the finer one it must differ from.
        for (approx, finer) in [
            ((Some(1e-2), 1e-10), (Some(1e-9), 1e-10)),
            ((None, 1e-6), (None, 0.0)),
        ] {
            let (banded, j0, k0) = run(approx, ROOM, ROOM);
            assert!(!banded);
            let cut = max(&k0, &run(finer, ROOM, ROOM).2);
            assert!(cut > 1e-9, "vacuous: {approx:?} moves K by {cut:e}");
            for (numeric, capacity) in [(ROOM, small), (small, ROOM)] {
                let (banded, j, k) = run(approx, numeric, capacity);
                assert!(banded, "{approx:?}: not recorded");
                assert!(max(&j, &j0) < 1e-11 && max(&k, &k0) < 1e-11, "{approx:?}");
            }
        }
    }

    /// The four routes `resolve_k_builder`'s warning can name. The two
    /// `df_k_present = false` cases with `need_k = false` or `omega > 0` are
    /// exactly `solve_rhf`'s `df_k_skipped` runs, which used to be told
    /// exchange came from "the direct 4-centre builder".
    #[test]
    fn exchange_route_names_the_builder_actually_used() {
        let pure = exchange_route_when_df_active(false, false, 0.0);
        assert!(pure.contains("no exact exchange"), "{pure}");
        let rsh = exchange_route_when_df_active(false, true, 0.3);
        assert!(rsh.contains("SR/LR density-fitted"), "{rsh}");
        for route in [pure, rsh] {
            assert!(!route.contains("4-centre"), "{route}");
        }
        assert_eq!(
            exchange_route_when_df_active(true, true, 0.0),
            "exchange comes from DF-K"
        );
        assert_eq!(
            exchange_route_when_df_active(false, true, 0.0),
            "exchange comes from the direct 4-centre builder"
        );
    }

    /// `k_builder = "direct"` under an active DF-K (the `run_dft` hybrid
    /// default) is as inert as `"link"` and must say so: a warning limited to
    /// `"link"`/`"cosx"` leaves a `"direct"` that never ran silent.
    ///
    /// MUTATION: restrict the warning to `matches!(kb, "link" | "cosx")`
    /// and the `"direct"` arms go RED; drop the `!need_k` lead and the two
    /// pure-functional arms go RED.
    #[test]
    fn direct_overridden_by_density_fitting_is_warned_like_link() {
        // (kb, df_k_active, df_k_present, need_k, omega, expected route)
        let cases = [
            // Global hybrid / HF with RI-K: exchange from DF-K.
            ("direct", true, true, true, 0.0, "exchange comes from DF-K"),
            ("link", true, true, true, 0.0, "exchange comes from DF-K"),
            // Pure functional under DF-J (+ a dropped DF-K): no K at all.
            ("direct", true, false, false, 0.0, "no exact exchange"),
            ("direct", false, false, false, 0.0, "no exact exchange"),
            // Range-separated: SR/LR fitters, the main DF-K dropped.
            ("direct", true, false, true, 0.3, "SR/LR density-fitted"),
        ];
        for (kb, k_active, k_present, need_k, omega, route) in cases {
            let msg = k_builder_ignored_warning(
                KBuilderKind::parse(kb).unwrap(),
                k_active,
                k_present,
                need_k,
                omega,
            )
            .unwrap_or_else(|| panic!("{kb} {k_active} {need_k} {omega}: no warning"));
            // A pure functional builds no exchange fitter, so the lead names
            // the missing exact exchange rather than active density fitting.
            let lead = if need_k {
                "density-fitted J/K is active"
            } else {
                "the functional uses no exact exchange"
            };
            assert!(
                msg.contains(&format!("k_builder = \"{kb}\" is IGNORED because {lead}")),
                "{msg}"
            );
            assert!(msg.contains(route), "{msg}");
        }
    }

    /// DF-J alone next to a consumed ω = 0 exact exchange (HF, or a global
    /// hybrid with `df_k_aux = ""`): K comes from the builder named, so
    /// `"direct"` does not warn and `"link"` and `"cosx"` are constructed.
    #[test]
    fn a_named_builder_runs_beside_df_j_alone() {
        assert_eq!(
            k_builder_ignored_warning(KBuilderKind::Direct, false, false, true, 0.0),
            None
        );
        for kb in [KBuilderKind::Link, KBuilderKind::Cosx] {
            assert_eq!(
                resolve_k_builder(Some(kb), false, false, true, 0.0),
                Some(kb)
            );
        }
    }

    /// Without any density fitting nothing overrides `"direct"`: it resolves
    /// to the (default) direct builder, `Ok(None)`, with no warning path
    /// reached; `"link"` resolves to itself. Unchanged by the fix.
    #[test]
    fn direct_without_density_fitting_resolves_unchanged() {
        for need_k in [true, false] {
            assert_eq!(
                resolve_k_builder(Some(KBuilderKind::Direct), false, false, need_k, 0.0),
                None
            );
        }
        assert_eq!(
            resolve_k_builder(Some(KBuilderKind::Link), false, false, true, 0.0),
            Some(KBuilderKind::Link)
        );
    }
}

/// `DeltaFock`'s exactness anchors: K accumulated over ΔD builds equals the
/// full-density build at a mid-SCF density.
#[cfg(test)]
mod delta_fock_tests {
    use super::*;
    use crate::cosx_k::{CosxConfig, CosxHalfTransform, CosxK};
    use crate::link_k::LinkK;
    use crate::rhf::{solve_rhf, RhfConfig};
    use crate::screening::SchwarzBounds;

    const WATER: &str =
        "3\nwater\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";

    fn setup() -> (Molecule, PreparedBasis, SchwarzBounds) {
        let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
        let bs = ferric_core::basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        (mol, prep, bounds)
    }

    /// The (unconverged) density after `iters` direct RHF iterations.
    fn mid_scf_density(
        mol: &Molecule,
        prep: &PreparedBasis,
        bounds: &SchwarzBounds,
        iters: usize,
    ) -> Array2<f64> {
        let cfg = RhfConfig::default().with_max_iter(iters);
        let r = solve_rhf(
            &ParallelContext::default(),
            mol,
            prep,
            Operator::coulomb(),
            bounds,
            &cfg,
        )
        .unwrap();
        r.density_total
    }

    /// Drive `DeltaFock` through iterations 1..=9 on a sequence of densities
    /// (full, seven incremental, then the periodic full rebuild), and return
    /// the largest `max|K_acc − K_full(D_iter)|` over the incremental
    /// iterations, plus whether iteration 9 (a full rebuild) is bitwise the
    /// fresh build.
    fn drive(kb: &mut dyn KBuilder, ds: &[Array2<f64>]) -> (f64, bool) {
        drive_with(
            |src, out| {
                kb.update_density(src);
                kb.build(src, out)
            },
            ds,
        )
    }

    /// [`drive`] for any linear build (`build(D, out)` overwrites `out`).
    fn drive_with(
        mut b: impl FnMut(&Array2<f64>, &mut Array2<f64>) -> Result<usize, FerricError>,
        ds: &[Array2<f64>],
    ) -> (f64, bool) {
        let n = ds[0].nrows();
        let mut delta = DeltaFock::new(true);
        let mut worst = 0.0f64;
        let mut last_bitwise = false;
        for (i, d) in ds.iter().enumerate() {
            let iter = i + 1;
            let incremental = delta.incremental(iter);
            let mut k_acc = Array2::<f64>::zeros((n, n));
            delta.build(iter, &[d], &mut [&mut k_acc], &mut b).unwrap();
            let mut k_full = Array2::<f64>::zeros((n, n));
            b(d, &mut k_full).unwrap();
            let diff = (&k_acc - &k_full)
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()));
            if incremental {
                worst = worst.max(diff);
            } else {
                last_bitwise = k_acc == k_full;
            }
        }
        (worst, last_bitwise)
    }

    /// Nine distinct mid-SCF densities: iterations 2..=10 of a direct RHF.
    fn densities(mol: &Molecule, prep: &PreparedBasis, bounds: &SchwarzBounds) -> Vec<Array2<f64>> {
        (2..=10)
            .map(|k| mid_scf_density(mol, prep, bounds, k))
            .collect()
    }

    /// The DirectJ beside LinK (item c): J from accumulated ΔD equals J from
    /// the full density to round-off on the same schedule.
    #[test]
    fn delta_fock_direct_j_matches_full_build_at_mid_scf() {
        use crate::fock::JBuilder;
        let (mol, prep, bounds) = setup();
        let ds = densities(&mol, &prep, &bounds);
        let ctx = ParallelContext::default();
        let mut dj = crate::direct_j::DirectJ::new(&ctx, &prep, &bounds, 1e-12, usize::MAX);
        let (worst, bitwise) = drive_with(|s, o| dj.build(s, o), &ds);
        eprintln!("DirectJ: max|J_acc - J_full| over incremental iterations = {worst:.3e}");
        assert!(worst < 1e-10, "DirectJ ΔD accumulation off by {worst:.3e}");
        assert!(bitwise);
    }

    #[test]
    fn delta_fock_link_matches_full_build_at_mid_scf() {
        let (mol, prep, bounds) = setup();
        let ds = densities(&mol, &prep, &bounds);
        // The densities must actually move, or the test cannot fail.
        let moved = (&ds[1] - &ds[0]).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(moved > 1e-4, "mid-SCF densities barely move ({moved:.2e})");
        let ctx = ParallelContext::default();
        let mut link = LinkK::new(&ctx, &prep, &bounds, Operator::coulomb(), 1e-12, usize::MAX);
        let (worst, bitwise) = drive(&mut link, &ds);
        eprintln!("LinK: max|K_acc - K_full| over incremental iterations = {worst:.3e}");
        assert!(worst < 1e-10, "LinK ΔD accumulation off by {worst:.3e}");
        assert!(
            bitwise,
            "the periodic full rebuild must be the plain build bit for bit"
        );
    }

    /// COSX with every density-dependent truncation off (no pair screen,
    /// dense half transforms): linearity is exact, so the bar is round-off.
    #[test]
    fn delta_fock_cosx_matches_full_build_in_the_trivial_limit() {
        let (mol, prep, bounds) = setup();
        let ds = densities(&mol, &prep, &bounds);
        let ctx = ParallelContext::default();
        let cfg = CosxConfig {
            screen_thresh: None,
            half_transform: CosxHalfTransform::Dense,
            ..CosxConfig::default()
        };
        let mut cosx = CosxK::new(&ctx, &mol, &prep, cfg, usize::MAX).unwrap();
        let (worst, bitwise) = drive(&mut cosx, &ds);
        eprintln!("COSX (unscreened, dense): max|K_acc - K_full| = {worst:.3e}");
        assert!(worst < 1e-10, "COSX ΔD accumulation off by {worst:.3e}");
        assert!(
            bitwise,
            "the periodic full rebuild must be the plain build bit for bit"
        );
    }

    /// COSX at its DEFAULT screens: ΔD screening drops a different set than
    /// D screening, so the accumulated K differs from the full build by the
    /// screens' error (measured 1.4e-6), not by round-off. That is why
    /// `CosxK::incremental_exact` is `false` and the SCF never feeds COSX a
    /// ΔD. Pinned both ways: below the grid error (~1e-4), and ABOVE
    /// round-off, so a COSX change that makes ΔD exact fails here and the
    /// exclusion can be revisited.
    #[test]
    fn delta_fock_cosx_default_screens_are_not_exact_under_delta_d() {
        let (mol, prep, bounds) = setup();
        let ds = densities(&mol, &prep, &bounds);
        let ctx = ParallelContext::default();
        let mut cosx = CosxK::new(&ctx, &mol, &prep, CosxConfig::default(), usize::MAX).unwrap();
        let (worst, bitwise) = drive(&mut cosx, &ds);
        eprintln!("COSX (default screens): max|K_acc - K_full| = {worst:.3e}");
        assert!(worst < 1e-4, "COSX ΔD accumulation off by {worst:.3e}");
        assert!(
            worst > 1e-9,
            "COSX ΔD is now exact ({worst:.3e}): revisit incremental_exact"
        );
        assert!(bitwise);
        assert!(!cosx.incremental_exact());
    }

    /// Two channels (open shell) and `invalidate`: an invalidated
    /// accumulator's next build is a full one, bitwise.
    #[test]
    fn delta_fock_two_channels_and_invalidate() {
        let (mol, prep, bounds) = setup();
        let ds = densities(&mol, &prep, &bounds);
        let ctx = ParallelContext::default();
        let mut link = LinkK::new(&ctx, &prep, &bounds, Operator::coulomb(), 1e-12, usize::MAX);
        let n = ds[0].nrows();
        let mut delta = DeltaFock::new(true);
        let half: Vec<Array2<f64>> = ds.iter().map(|d| d * 0.5).collect();
        let build = |link: &mut LinkK<'_, SchwarzBounds>,
                     delta: &mut DeltaFock,
                     iter: usize,
                     a: &Array2<f64>,
                     b: &Array2<f64>| {
            let (mut ka, mut kb) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
            delta
                .build(iter, &[a, b], &mut [&mut ka, &mut kb], |src, out| {
                    link.update_density(src);
                    link.build(src, out)
                })
                .unwrap();
            (ka, kb)
        };
        build(&mut link, &mut delta, 1, &ds[0], &half[0]);
        let (ka, kb) = build(&mut link, &mut delta, 2, &ds[1], &half[2]);
        let mut fa = Array2::zeros((n, n));
        let mut fb = Array2::zeros((n, n));
        link.update_density(&ds[1]);
        link.build(&ds[1], &mut fa).unwrap();
        link.update_density(&half[2]);
        link.build(&half[2], &mut fb).unwrap();
        let da = (&ka - &fa).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let db = (&kb - &fb).iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            da < 1e-10 && db < 1e-10,
            "channels mixed: {da:.3e} {db:.3e}"
        );
        delta.invalidate();
        assert!(!delta.incremental(3));
        let (ka, _) = build(&mut link, &mut delta, 3, &ds[3], &half[3]);
        let mut f3 = Array2::zeros((n, n));
        link.update_density(&ds[3]);
        link.build(&ds[3], &mut f3).unwrap();
        assert_eq!(ka, f3, "build after invalidate must be the full build");
    }
}
