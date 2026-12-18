//! Long-range (erf) exchange of a range-separated hybrid in the closed-shell
//! SCF: the builder that supplies it every iteration (`rsh_lr_exchange`) and
//! the optional anchored exact correction (`rsh_lr_anchor`).
//!
//! # Builders (`rsh_lr_exchange`)
//!
//! * [`RshLrExchange::Fitted`] (default): the erf RI-K fitter
//!   (`fock_assembly::build_rsh_dfk_pair`).
//! * [`RshLrExchange::Cosx`]: seminumerical exchange on the COSX SCF grid
//!   (`cosx_k::CosxK` with `CosxConfig::operator = erf(ω)`). The erf
//!   three-index tensor is not built. Neither the COSX final-grid pass nor the
//!   grid schedule runs for this band: the reported energy is the SCF-grid
//!   energy, or the exact one with an anchor.
//!
//! # Anchored exact correction (`rsh_lr_anchor`)
//!
//! With `K_c` the configured builder and `K_x` exact erf LinK, the Fock matrix
//! uses
//!
//! ```text
//!   K_lr(D) = K_x(D_r) + s K_c(δ / s),     δ = D − D_r,  s = max|δ|,
//! ```
//!
//! exact at `D = D_r`, with the response of `K_c` in between. Before the
//! anchor `K_c(D)` runs alone. The first anchor is set at the first build
//! whose incoming `rms ΔD` is below [`RshLrAnchor::threshold`], and DIIS
//! restarts there (the operator changed).
//!
//! **Why `K_c(δ)` and not `K_c(D) − K_c(D_r)`.** The two agree for a linear
//! builder, but COSX screens on `|D|`, so it is not linear: the difference
//! of two full-density builds carries screening noise that does not shrink
//! as `D → D_r` (about 2e-7 on C8H18 / def2-SVP on the (10, 14) grid). The
//! SCF then stalls at max|ΔD| ~1e-5, fails verification and re-anchors. The
//! direct form builds `K_c` of the small difference density itself, scaled
//! to unit size as LinK's density is (`s`), so its error is relative to `δ`.
//!
//! **Verification.** When the SCF's gate passes on a Fock matrix that was not
//! built exactly, the next build is exact at the same density and re-anchors
//! there. The gate is then re-checked on one DIIS step from that exact Fock
//! matrix: the step must move the density by less than the SCF's
//! `density_conv` (rms; 10× for the max element), and the exact energy may not
//! differ by `energy_conv` or more from the anchored energy of the same
//! density. DIIS restarts either way (the anchor moved). Pass: the SCF takes
//! one more step on the new anchor and stops at the next passed gate. Fail:
//! the SCF continues and its next converged gate is verified again. After
//! [`RshLrAnchor::max_anchors`] anchors every remaining build is exact, so the
//! fixed point is the exact-LR SCF in every case. The reported energy is
//! exact to second order in `δ` ([`anchored_energy_correction`])

use ndarray::Array2;

use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::operator::Operator;

use crate::fock::KBuilder;
use ferric_integrals::basis_bridge::PreparedBasis;

/// How a range-separated functional's long-range (erf) exchange is built
/// every iteration ([`crate::rhf::RhfConfig::rsh_lr_exchange`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RshLrExchange {
    /// The erf RI-K fitter (the SR/LR pair, or the LR fitter beside an exact
    /// SR band).
    #[default]
    Fitted,
    /// COSX on the erf kernel, on the SCF grid of `RhfConfig::cosx`.
    Cosx,
    /// Exact erf LinK every iteration (the reference the anchor converges
    /// to; no fitter, no grid).
    Link,
}

impl RshLrExchange {
    /// `"fitted"`, `"cosx"` or `"link"` (case-insensitive).
    pub fn parse(s: &str) -> Result<Self, FerricError> {
        match s.to_ascii_lowercase().as_str() {
            "fitted" => Ok(Self::Fitted),
            "cosx" => Ok(Self::Cosx),
            "link" => Ok(Self::Link),
            other => Err(FerricError::General(format!(
                "rsh_lr_exchange = {other:?}: expected \"fitted\", \"cosx\" or \"link\""
            ))),
        }
    }

    /// The spelling [`Self::parse`] accepts.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fitted => "fitted",
            Self::Cosx => "cosx",
            Self::Link => "link",
        }
    }
}

/// The anchored exact long-range correction
/// ([`crate::rhf::RhfConfig::rsh_lr_anchor`]; module doc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RshLrAnchor {
    /// `rms ΔD` below which the first anchor is set.
    pub threshold: f64,
    /// Anchors (the first one included) before every remaining build is
    /// exact.
    pub max_anchors: usize,
}

impl RshLrAnchor {
    /// 1e-3: the prototype measured 1e-2, 1e-3 and 1e-4 to give the same
    /// exact-build count (2) on linear alkanes C8 to C64.
    pub const DEFAULT_THRESHOLD: f64 = 1e-3;
    /// 3 anchors, then exact every iteration.
    pub const DEFAULT_MAX_ANCHORS: usize = 3;

    /// `anchor` (`"link"`, the only exact builder) at `threshold` (`None` =
    /// [`Self::DEFAULT_THRESHOLD`]). The threshold must be finite and > 0.
    pub fn parse(anchor: &str, threshold: Option<f64>) -> Result<Self, FerricError> {
        if !anchor.eq_ignore_ascii_case("link") {
            return Err(FerricError::General(format!(
                "rsh_lr_anchor = {anchor:?}: expected \"link\" (or unset)"
            )));
        }
        let t = threshold.unwrap_or(Self::DEFAULT_THRESHOLD);
        if !(t.is_finite() && t > 0.0) {
            return Err(FerricError::General(format!(
                "rsh_lr_anchor_threshold = {t}: must be finite and > 0"
            )));
        }
        Ok(Self {
            threshold: t,
            max_anchors: Self::DEFAULT_MAX_ANCHORS,
        })
    }
}

impl Default for RshLrAnchor {
    fn default() -> Self {
        Self {
            threshold: Self::DEFAULT_THRESHOLD,
            max_anchors: Self::DEFAULT_MAX_ANCHORS,
        }
    }
}

/// What a closed-shell RSH SCF did with its long-range exchange
/// (`ScfResult::rsh_lr`). `None` on the default route (fitted, no anchor) and
/// for every non-RSH run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RshLrRecord {
    /// The builder used every iteration.
    pub exchange: RshLrExchange,
    /// Whether the anchored exact correction was on.
    pub anchored: bool,
    /// Exact (erf LinK) long-range builds.
    pub exact_builds: usize,
    /// Builds with the configured builder (`K_c`).
    pub cheap_builds: usize,
    /// Anchors set (the first one and every re-anchor).
    pub anchors: usize,
    /// Verifications whose re-checked gate failed.
    pub failed_verifications: usize,
    /// `rsh_sr_ace`: the refresh interval of the short-range exchange
    /// ([`crate::rsh_sr_ace`]); `None` = exact short range every iteration
    /// (or fitted).
    pub sr_ace: Option<usize>,
    /// Exact short-range (erfc LinK) builds of the route (0 when the short
    /// range is fitted).
    pub sr_exact_builds: usize,
    /// Short-range builds served by the frozen ACE operator.
    pub sr_frozen_builds: usize,
}

/// The closed-shell long-range builder: COSX (owned) or the env's erf fitter
/// (borrowed per call), and the anchor state.
pub(crate) struct RshLr<'a> {
    exchange: RshLrExchange,
    cosx: Option<crate::cosx_k::CosxK<'a>>,
    /// Screening bounds of `erf(ω)` for exact LinK (`Link`, or an anchor).
    exact_bounds: Option<crate::screening::SchwarzBounds>,
    anchor: Option<AnchorState>,
    cheap_builds: usize,
    exact_builds: usize,
    /// `rsh_sr_ace`: the short-range exchange's frozen-operator schedule.
    sr: Option<crate::rsh_sr_ace::SrAce>,
    /// Exact short-range builds when no schedule is on (counted for the
    /// record).
    sr_plain_builds: usize,
}

/// The anchor's state between Fock builds.
struct AnchorState {
    cfg: RshLrAnchor,
    /// `K_x(D_r)`; `None` before the first anchor.
    kx_r: Option<Array2<f64>>,
    /// The anchor density `D_r`.
    d_r: Option<Array2<f64>>,
    /// [`RshLr::energy_correction`] of the last build.
    e_corr: f64,
    /// A verification passed: a converged gate stands once `polish` is 0.
    verified: bool,
    /// Converged gates still to iterate through after a passed verification.
    polish: usize,
    anchors: usize,
    failed_verifications: usize,
    /// The next build is exact at the current density (a verification).
    pending_exact: bool,
    /// The last build was exact (anchor, verification or exact mode).
    last_exact: bool,
    /// The last build set an anchor: the caller restarts DIIS.
    diis_reset: bool,
}

/// What [`RshLr::build`] needs from the solve.
pub(crate) struct LrInputs<'r, 'a> {
    pub ctx: &'r ParallelContext,
    pub prep: &'r PreparedBasis,
    pub omega: f64,
    pub thresh: f64,
    pub budget: usize,
    /// The env's erf fitter (`Fitted` only).
    pub dfk_lr: Option<&'r std::cell::RefCell<crate::df_k::DfK<'a>>>,
}

impl<'a> RshLr<'a> {
    /// The state for `config`, or `None` on the default route (fitted, no
    /// anchor), which keeps the pre-existing Fock assembly.
    pub(crate) fn new(
        ctx: &'a ParallelContext,
        mol: &'a ferric_core::mol::Molecule,
        prep: &'a PreparedBasis,
        config: &crate::rhf::RhfConfig,
        bounds_for_gc: &crate::screening::SchwarzBounds,
        omega: f64,
        budget: usize,
    ) -> Result<Option<Self>, FerricError> {
        if !nondefault_route(config, omega) {
            return Ok(None);
        }
        check_route(config.rsh_lr_exchange, config.rsh_lr_anchor)?;
        let sr = check_sr_ace(config, omega)?.map(crate::rsh_sr_ace::SrAce::new);
        let cosx = if config.rsh_lr_exchange == RshLrExchange::Cosx {
            let mut cfg = crate::fock_assembly::cosx_config_for_scf(&config.cosx, bounds_for_gc)?;
            cfg.operator = Operator::erf(omega);
            cfg.final_grid = None;
            cfg.schedule = None;
            Some(crate::cosx_k::CosxK::new(ctx, mol, prep, cfg, budget)?)
        } else {
            None
        };
        let exact_bounds =
            if config.rsh_lr_exchange == RshLrExchange::Link || config.rsh_lr_anchor.is_some() {
                // CSAM is not a rigorous bound for an attenuated kernel; use CSB
                // there, as the exact short-range route does.
                let kind = match config.screening {
                    crate::screening::ScreeningKind::Csam => crate::screening::ScreeningKind::Csb,
                    kind => kind,
                };
                let bounds = crate::screening::SchwarzBounds::compute_for_screening(
                    Operator::erf(omega),
                    prep,
                    kind,
                )?;
                bounds.gc.set_request(config.gc_rotation);
                Some(bounds)
            } else {
                None
            };
        let anchor = config.rsh_lr_anchor.map(|cfg| AnchorState {
            cfg,
            kx_r: None,
            d_r: None,
            e_corr: 0.0,
            verified: false,
            polish: 0,
            anchors: 0,
            failed_verifications: 0,
            pending_exact: false,
            last_exact: false,
            diis_reset: false,
        });
        Ok(Some(Self {
            exchange: config.rsh_lr_exchange,
            cosx,
            exact_bounds,
            anchor,
            cheap_builds: 0,
            exact_builds: 0,
            sr,
            sr_plain_builds: 0,
        }))
    }

    /// `K_sr(D)` for the short band of an exact-short-range route
    /// (`rsh_sr_exchange = "link"`): exact erfc LinK, or under `rsh_sr_ace`
    /// the frozen operator between exact builds ([`crate::rsh_sr_ace`]).
    /// `d_occ` is the bare occupied block of `d = 2 c cᵀ` when the SCF has
    /// it; `orth` is `(S, X, nocc)`.
    pub(crate) fn sr_k(
        &mut self,
        sr: &crate::fock_assembly::ExactSr<'_>,
        d: &Array2<f64>,
        d_occ: Option<&Array2<f64>>,
        orth: (&Array2<f64>, &Array2<f64>, usize),
    ) -> Result<(Array2<f64>, usize), FerricError> {
        match self.sr.as_mut() {
            Some(ace) => {
                let orb = crate::rsh_sr_ace::SrOrbitals {
                    c_occ: d_occ,
                    nocc: orth.2,
                    s: orth.0,
                    x: orth.1,
                };
                ace.build(sr, &orb, d)
            }
            None => {
                self.sr_plain_builds += 1;
                crate::fock_assembly::exact_sr_k(sr, d)
            }
        }
    }

    /// The short band's correction to the trace energy, in units of
    /// `−¼ c_sr` (0 without `rsh_sr_ace` and after an exact build).
    pub(crate) fn sr_energy_correction(&self) -> f64 {
        self.sr
            .as_ref()
            .map_or(0.0, crate::rsh_sr_ace::SrAce::energy_correction)
    }

    /// `K_c(D)` for the closed-shell total density `d` (`c_occ` the bare
    /// occupied MOs of `d = 2 c_occ c_occᵀ` when known).
    fn cheap(
        &mut self,
        inp: &LrInputs<'_, '_>,
        d: &Array2<f64>,
        c_occ: Option<&Array2<f64>>,
    ) -> Result<(Array2<f64>, usize), FerricError> {
        if self.exchange == RshLrExchange::Link {
            return self.exact(inp, d);
        }
        self.cheap_builds += 1;
        let mut k = Array2::<f64>::zeros(d.raw_dim());
        match self.cosx.as_mut() {
            Some(cosx) => {
                cosx.build(d, &mut k)?;
            }
            None => {
                let mut dfk = inp
                    .dfk_lr
                    .ok_or_else(|| {
                        FerricError::General("rsh_lr: the erf fitter was not built".into())
                    })?
                    .borrow_mut();
                if let Some(c) = c_occ {
                    dfk.build_from_occ(c, &mut k)?;
                    k *= 2.0;
                } else {
                    dfk.build(d, &mut k)?;
                }
            }
        }
        Ok((k, 0))
    }

    /// `K_x(D)`: exact erf LinK, counted.
    fn exact(
        &mut self,
        inp: &LrInputs<'_, '_>,
        d: &Array2<f64>,
    ) -> Result<(Array2<f64>, usize), FerricError> {
        let bounds = self
            .exact_bounds
            .as_ref()
            .ok_or_else(|| FerricError::General("rsh_lr: no erf bounds for LinK".into()))?;
        self.exact_builds += 1;
        exact_lr_k(inp, bounds, d)
    }

    /// `K_lr(D)` for this iteration (module doc), for the total density `d`.
    /// `dp_rms` is the incoming density change (INFINITY before the first
    /// rebuild). Returns K and the exact build's shell quartets.
    pub(crate) fn build(
        &mut self,
        inp: &LrInputs<'_, '_>,
        d: &Array2<f64>,
        c_occ: Option<&Array2<f64>>,
        dp_rms: f64,
    ) -> Result<(Array2<f64>, usize), FerricError> {
        let Some(a) = self.anchor.as_ref() else {
            return self.cheap(inp, d, c_occ);
        };
        if a.anchors >= a.cfg.max_anchors {
            let (k, q) = self.exact(inp, d)?;
            let a = self.anchor.as_mut().expect("anchor");
            a.pending_exact = false;
            a.last_exact = true;
            a.e_corr = 0.0;
            return Ok((k, q));
        }
        let anchor_now = a.pending_exact || (a.kx_r.is_none() && dp_rms < a.cfg.threshold);
        if anchor_now {
            let (kx, q) = self.exact(inp, d)?;
            let a = self.anchor.as_mut().expect("anchor");
            a.anchors += 1;
            a.kx_r = Some(kx.clone());
            a.d_r = Some(d.clone());
            a.e_corr = 0.0;
            a.pending_exact = false;
            a.last_exact = true;
            a.diis_reset = true;
            return Ok((kx, q));
        }
        let (Some(kx_r), Some(d_r)) = (a.kx_r.clone(), a.d_r.as_ref()) else {
            // Before the first anchor: the cheap builder alone.
            let (kc, _) = self.cheap(inp, d, c_occ)?;
            let a = self.anchor.as_mut().expect("anchor");
            a.last_exact = false;
            a.e_corr = 0.0;
            return Ok((kc, 0));
        };
        // The direct form (module doc): s K_c(δ / s), δ = D − D_r.
        let delta = d - d_r;
        let s = delta.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let kc_delta = if s > 0.0 {
            let (mut k, _) = self.cheap(inp, &(&delta / s), None)?;
            k *= s;
            k
        } else {
            Array2::<f64>::zeros(d.raw_dim())
        };
        let a = self.anchor.as_mut().expect("anchor");
        a.last_exact = false;
        a.e_corr =
            anchored_energy_correction(&delta, &kc_delta, &kx_r, a.d_r.as_ref().expect("d_r"));
        Ok((kx_r + kc_delta, 0))
    }

    /// Whether the last Fock matrix's long-range exchange was exact (always
    /// `true` without an anchor: there is nothing to verify).
    pub(crate) fn last_build_exact(&self) -> bool {
        self.anchor.as_ref().is_none_or(|a| a.last_exact)
            && self
                .sr
                .as_ref()
                .is_none_or(crate::rsh_sr_ace::SrAce::last_build_exact)
    }

    /// Whether a converged gate must be re-checked against an exact Fock
    /// matrix: an anchor is configured and the builds are not yet all exact
    /// (after `max_anchors` every build is exact and the gate stands).
    pub(crate) fn needs_verification(&self) -> bool {
        self.anchor
            .as_ref()
            .is_some_and(|a| !a.verified && (a.anchors < a.cfg.max_anchors || !a.last_exact))
            || self
                .sr
                .as_ref()
                .is_some_and(crate::rsh_sr_ace::SrAce::needs_verification)
    }

    /// A verification passed: the SCF continues on the anchor it set (at the
    /// verified density) and its next converged gate stands.
    pub(crate) fn mark_verified(&mut self) {
        if let Some(a) = self.anchor.as_mut() {
            a.verified = true;
            a.polish = 1;
        }
        if let Some(s) = self.sr.as_mut() {
            s.mark_verified();
        }
    }

    /// Whether a converged gate right after a passed verification must be
    /// iterated through (once): that gate measures only the verification's
    /// own step, taken from a DIIS history of the previous anchor, so one
    /// more step on the new anchor is taken before the gate stands. Measured
    /// on C8H18/def2-SVP with COSX (10, 14): stopping at that first gate left
    /// 7e-11 Eh against exact LR every iteration converged to rms ΔD < 1e-9.
    pub(crate) fn take_polish(&mut self) -> bool {
        self.anchor.as_mut().is_some_and(|a| {
            let p = a.polish > 0;
            a.polish = a.polish.saturating_sub(1);
            p
        })
    }

    /// The last build's correction to the SCF's trace energy, in units of
    /// `−¼ c_lr` (the caller scales it): 0 after an exact build, otherwise
    /// [`anchored_energy_correction`].
    pub(crate) fn energy_correction(&self) -> f64 {
        self.anchor.as_ref().map_or(0.0, |a| a.e_corr)
    }

    /// Ask for the next build to be exact at the current density.
    pub(crate) fn request_exact(&mut self) {
        if let Some(a) = self.anchor.as_mut() {
            a.pending_exact = true;
        }
        if let Some(s) = self.sr.as_mut() {
            s.request_exact();
        }
    }

    /// Whether the last build set an anchor (DIIS must restart); clears it.
    pub(crate) fn take_diis_reset(&mut self) -> bool {
        let anchored = self
            .anchor
            .as_mut()
            .is_some_and(|a| std::mem::take(&mut a.diis_reset));
        // Both flags are taken: either operator changing restarts DIIS.
        let sr = self
            .sr
            .as_mut()
            .is_some_and(crate::rsh_sr_ace::SrAce::take_diis_reset);
        anchored | sr
    }

    /// Record a failed verification.
    pub(crate) fn note_failed_verification(&mut self) {
        if let Some(a) = self.anchor.as_mut() {
            a.failed_verifications += 1;
        }
        if let Some(s) = self.sr.as_mut() {
            s.note_failed_verification();
        }
    }

    /// The record for `ScfResult::rsh_lr`.
    pub(crate) fn record(&self) -> RshLrRecord {
        let a = self.anchor.as_ref();
        let (sr_exact, sr_frozen) = self
            .sr
            .as_ref()
            .map_or((self.sr_plain_builds, 0), crate::rsh_sr_ace::SrAce::counts);
        RshLrRecord {
            exchange: self.exchange,
            anchored: a.is_some(),
            exact_builds: self.exact_builds,
            cheap_builds: self.cheap_builds,
            anchors: a.map_or(0, |a| a.anchors),
            failed_verifications: a.map_or(0, |a| a.failed_verifications).max(
                self.sr
                    .as_ref()
                    .map_or(0, crate::rsh_sr_ace::SrAce::failed_verifications),
            ),
            sr_ace: self.sr.as_ref().map(crate::rsh_sr_ace::SrAce::refresh),
            sr_exact_builds: sr_exact,
            sr_frozen_builds: sr_frozen,
        }
    }
}

/// The anchored long-range exchange energy's correction to the trace formula
/// the SCF evaluates, in units of `−¼ c_lr`.
///
/// With `δ = D − D_r`, the Fock matrix uses `K = K_x(D_r) + K_c(δ)` and the
/// reported energy is `E(D) = −¼c[tr(D_r K_x(D_r)) + 2 tr(δ K_x(D_r)) +
/// tr(δ K_c(δ))]`: the exact long-range energy at `D_r` plus its exact
/// first-order term, with only the second-order term from the cheap builder,
/// so `E − E_x = −¼c tr(δ (K_c − K_x)(δ))`. The trace formula with `K` gives
/// `−¼c tr(D K)`; the difference is `tr(δ K_x(D_r)) − tr(D_r K_c(δ))` times
/// `−¼c`. (The trace formula alone is first order in the cheap builder's
/// error, and COSX's bilinear form is not exactly symmetric: that left
/// 1.5e-8 Eh on C8H18/def2-SVP on the (10, 14) grid.)
fn anchored_energy_correction(
    delta: &Array2<f64>,
    kc_delta: &Array2<f64>,
    kx_r: &Array2<f64>,
    d_r: &Array2<f64>,
) -> f64 {
    let mut acc = 0.0;
    ndarray::Zip::from(delta)
        .and(kc_delta)
        .and(kx_r)
        .and(d_r)
        .for_each(|&x, &c, &k, &r| acc += x * k - r * c);
    acc
}

/// `K[erf(ω)](D)` exactly, from LinK on `bounds`.
fn exact_lr_k(
    inp: &LrInputs<'_, '_>,
    bounds: &crate::screening::SchwarzBounds,
    d: &Array2<f64>,
) -> Result<(Array2<f64>, usize), FerricError> {
    crate::fock_assembly::exact_link_k(
        inp.ctx,
        inp.prep,
        bounds,
        Operator::erf(inp.omega),
        (inp.thresh, inp.budget),
        d,
    )
}

/// Whether `config` asks for a non-default long-range route (COSX or an
/// anchor) and the functional is range-separated (`omega > 0`), or for
/// `rsh_sr_ace`.
pub(crate) fn nondefault_route(config: &crate::rhf::RhfConfig, omega: f64) -> bool {
    // `rsh_sr_ace` counts at any omega: on a functional that is not
    // range-separated it is an error ([`check_sr_ace`]), not a no-op.
    config.rsh_sr_ace.is_some()
        || (omega > 0.0
            && (config.rsh_lr_exchange != RshLrExchange::Fitted || config.rsh_lr_anchor.is_some()))
}

/// Refuse a non-default long-range route for `what`: the open-shell solves,
/// stability analysis and the response-based paths need the erf fitter every
/// iteration, and an anchored energy is not variational.
pub(crate) fn refuse_nondefault(
    config: &crate::rhf::RhfConfig,
    omega: f64,
    what: &str,
) -> Result<(), FerricError> {
    if !nondefault_route(config, omega) {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "{} is not supported for {what}: the non-default long-range exchange routes are \
         implemented for the closed-shell RKS energy only. Use rsh_lr_exchange = \"fitted\" \
         without rsh_lr_anchor and rsh_sr_ace.",
        route_name(config)
    )))
}

/// `rsh_lr_exchange = "x"`, plus ` with rsh_lr_anchor = "link"` when anchored.
fn route_name(config: &crate::rhf::RhfConfig) -> String {
    let mut s = format!("rsh_lr_exchange = \"{}\"", config.rsh_lr_exchange.as_str());
    if config.rsh_lr_anchor.is_some() {
        s.push_str(" with rsh_lr_anchor = \"link\"");
    }
    if let Some(k) = config.rsh_sr_ace {
        s.push_str(&format!(" with rsh_sr_ace = {k}"));
    }
    s
}

/// [`check_sr_ace`] for `config`'s own functional (what a binding runs before
/// the SCF, so a bad request is an input error and not a solver failure).
pub fn preflight_sr_ace(config: &crate::rhf::RhfConfig) -> Result<(), FerricError> {
    check_sr_ace(config, config_omega(config)).map(|_| ())
}

/// The `rsh_sr_ace` refresh interval, validated against the functional and
/// the short-range builder: it compresses the EXACT short-range exchange, so
/// it needs a range-separated functional (`omega > 0`) and
/// `rsh_sr_exchange = "link"`. `None` when unset.
pub(crate) fn check_sr_ace(
    config: &crate::rhf::RhfConfig,
    omega: f64,
) -> Result<Option<usize>, FerricError> {
    let Some(k) = config.rsh_sr_ace else {
        return Ok(None);
    };
    crate::rsh_sr_ace::check_refresh(k)?;
    if omega <= 0.0 {
        return Err(FerricError::General(format!(
            "rsh_sr_ace = {k}: the functional is not range-separated (omega = 0), so there is \
             no short-range exchange to compress"
        )));
    }
    if config.rsh_sr_exchange != crate::fock_assembly::RshSrExchange::Link {
        return Err(FerricError::General(format!(
            "rsh_sr_ace = {k} compresses the exact short-range exchange: set \
             rsh_sr_exchange = \"link\" (it is \"fitted\")"
        )));
    }
    Ok(Some(k))
}

/// Refuse an anchor on the `"link"` builder: that long-range exchange is
/// already exact every iteration, so there is nothing to anchor.
pub fn check_route(
    exchange: RshLrExchange,
    anchor: Option<RshLrAnchor>,
) -> Result<(), FerricError> {
    if exchange == RshLrExchange::Link && anchor.is_some() {
        return Err(FerricError::General(
            "rsh_lr_anchor with rsh_lr_exchange = \"link\": the long-range exchange is \
             already exact every iteration, there is nothing to anchor. Use \"fitted\" or \
             \"cosx\" with the anchor."
                .into(),
        ));
    }
    Ok(())
}

/// `omega` of `config.xc` (0 without a functional or for a non-RSH one;
/// an unknown name is the SCF's own error, so 0 here).
pub(crate) fn config_omega(config: &crate::rhf::RhfConfig) -> f64 {
    let Some(def) = config
        .xc
        .as_deref()
        .and_then(|x| ferric_dft::libxc::xc_def_from_name(x).ok())
    else {
        return 0.0;
    };
    let omega = ferric_dft::libxc::k_mix_from_xc_def(&def).omega;
    match config.xc_omega {
        Some(w) if omega > 0.0 => w,
        _ => omega,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_round_trips_and_refuses_unknown() {
        for e in [
            RshLrExchange::Fitted,
            RshLrExchange::Cosx,
            RshLrExchange::Link,
        ] {
            assert_eq!(RshLrExchange::parse(e.as_str()).unwrap(), e);
        }
        assert_eq!(RshLrExchange::parse("COSX").unwrap(), RshLrExchange::Cosx);
        let err = RshLrExchange::parse("exact").unwrap_err().to_string();
        assert!(err.contains("rsh_lr_exchange"), "{err}");
    }

    /// Near the anchor the anchored COSX exchange must be LINEAR in
    /// `δ = D − D_r`: COSX screens on `|D|`, so the difference form
    /// `K_c(D) − K_c(D_r)` carries screening noise that does not shrink with
    /// `δ`, and an SCF on it stalls at max|ΔD| ~1e-5 and re-anchors
    /// (measured in the prototypes on C32H66). The direct form `s K_c(δ / s)`
    /// gives `(K − K_x(D_r)) / ε` independent of `ε`; the difference form
    /// misses that by far more than the tolerance at `ε = 1e-6` (rounding of
    /// `K − K_x(D_r)` alone is ~1e-10 relative there).
    #[test]
    fn anchored_cosx_exchange_is_linear_in_the_distance_from_the_anchor() {
        use ferric_core::basis;
        use ferric_core::mol::Molecule;
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
        let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let ctx = ParallelContext::default();
        let bounds = crate::screening::SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        let mut config = crate::rhf::RhfConfig {
            rsh_lr_exchange: RshLrExchange::Cosx,
            rsh_lr_anchor: Some(RshLrAnchor::default()),
            ..Default::default()
        };
        config.cosx.grid = crate::cosx_k::grid_from_parts(10, 14, None).unwrap();
        let omega = 0.3;
        let mut lr = RshLr::new(&ctx, &mol, &prep, &config, &bounds, omega, usize::MAX)
            .unwrap()
            .expect("non-default route");
        let inp = LrInputs {
            ctx: &ctx,
            prep: &prep,
            omega,
            thresh: 1e-12,
            budget: usize::MAX,
            dfk_lr: None,
        };
        let n = prep.nbasis();
        // A guess density (atom blocks, zero between atoms: COSX's |D|
        // screening sees elements on both sides of every threshold once a
        // small δ fills them in) and a symmetric direction E.
        let bs = basis::bundled("def2-svp").unwrap();
        let d_r = crate::guess::minao_projection_guess(&mol, &prep, &bs).unwrap();
        let e = Array2::from_shape_fn((n, n), |(i, j)| ((i * 7 + j * 7 + i * j) % 5) as f64 - 2.0);
        // The anchor: the first build below the threshold is exact at D_r.
        let (kx, _) = lr.build(&inp, &d_r, None, 0.0).unwrap();
        assert!(lr.last_build_exact());
        let slope = |lr: &mut RshLr<'_>, eps: f64| {
            let (k, _) = lr.build(&inp, &(&d_r + &(&e * eps)), None, 0.0).unwrap();
            assert!(!lr.last_build_exact());
            (k - &kx) / eps
        };
        let s1 = slope(&mut lr, 1e-3);
        let s2 = slope(&mut lr, 1e-6);
        let scale = s1.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let diff = (&s1 - &s2).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(scale > 1e-3, "no response: {scale}");
        assert!(
            diff <= 1e-7 * scale,
            "not linear in δ: {diff:e} of {scale:e}"
        );
        // The detector: the difference form on the same builder is not.
        let k0 = lr.cheap(&inp, &d_r, None).unwrap().0;
        let mut diff_slope =
            |eps: f64| (lr.cheap(&inp, &(&d_r + &(&e * eps)), None).unwrap().0 - &k0) / eps;
        let (t1, t2) = (diff_slope(1e-3), diff_slope(1e-6));
        let diff_form = (&t1 - &t2).iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        eprintln!("direct {diff:e}, difference form {diff_form:e}, scale {scale:e}");
        assert!(
            diff_form > 1e-7 * scale,
            "the difference form passes too: {diff_form:e} of {scale:e}"
        );
    }

    #[test]
    fn an_anchor_on_link_is_refused() {
        let a = Some(RshLrAnchor::default());
        assert!(check_route(RshLrExchange::Link, a).is_err());
        assert!(check_route(RshLrExchange::Link, None).is_ok());
        assert!(check_route(RshLrExchange::Cosx, a).is_ok());
        assert!(check_route(RshLrExchange::Fitted, a).is_ok());
    }

    #[test]
    fn anchor_parse_validates_name_and_threshold() {
        assert_eq!(
            RshLrAnchor::parse("link", None).unwrap(),
            RshLrAnchor::default()
        );
        assert_eq!(
            RshLrAnchor::parse("LinK", Some(1e-4)).unwrap().threshold,
            1e-4
        );
        assert!(RshLrAnchor::parse("cosx", None).is_err());
        for bad in [0.0, -1e-3, f64::NAN, f64::INFINITY] {
            assert!(RshLrAnchor::parse("link", Some(bad)).is_err(), "{bad}");
        }
    }
}
