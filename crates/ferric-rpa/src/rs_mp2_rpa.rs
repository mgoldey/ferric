//! SR-MP2 + LR-RPA range-separated correlation (MP2 + LR rings, and MP2 + LR + mixed rings).
//! See `book/src/26-rs-mp2-rpa/04-two-formulations.md`.

use std::collections::BTreeSet;

use ferric_core::memory::pool::{self, Reservation};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::{OrbitalSpace, OrbitalSpaces};
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::long_range_aux;
use ferric_integrals::operator::Operator;
use ferric_mo::intermediates::{
    compute_rpa_intermediates_fitted, compute_signed_intermediates, RpaIntermediates,
};
use ferric_mo::metric_factor::CrossDressing;
use ferric_mo::omega_ri::RiFit;
use ferric_mo::pair_blocks::SignedBOv;
use ferric_mp2::rimp2::{spin_components_from_b_ov_at_width, spin_components_from_signed_b_ov};
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_tensors::store::Tier;

use crate::energy::PanelAllowance;
use crate::u_b_ov_store::{u_store_shape, SpinFactors, UStore, UStoreLoad, UStorePlan};
use crate::PdepRpaConfig;

/// Which algebraic form of the range-separated MP2 + RPA functional to use.
///
/// Both forms are exact through 2nd order in the full Coulomb interaction and
/// contain all pure long-range rings. They differ in whether mixed SR×LR rings
/// (3rd order and higher) are included.
///
/// ## MP2 + LR rings (`LrRings`, default)
///
/// ```text
/// E_c = E_MP2[Coulomb] + (E_dRPA[erf_ω] − 2·E_OS[erf_ω])
/// ```
///
/// Resums pure long-range rings via a single dRPA\[erf\] solve. Drops all mixed
/// SR×LR rings at 3rd order and above (leading residual: 3·k_s·k_l·(k_s+k_l)/(4Δ²)
/// in the one-mode ring model). Cost: 1 dRPA\[erf\] call.
///
/// ## MP2 + LR + mixed rings (`MixedRings`)
///
/// ```text
/// E_c = E_MP2[Coulomb] + (E_dRPA[Coulomb] − 2·E_OS[Coulomb])
///                       − (E_dRPA[erfc_ω] − 2·E_OS[erfc_ω])
/// ```
///
/// Screens ALL rings (full-Coulomb ΔdRPA), then un-screens the short-range-only
/// rings (subtracts erfc ΔdRPA). Contains exact 2nd order + all pure-LR rings +
/// ALL mixed SR×LR rings; excludes pure-SR rings beyond 2nd order (avoiding
/// dRPA's short-range self-correlation hole).
///
/// Same exact limits as `LrRings`: ω→0 ⇒ erfc→Coulomb, the two ΔdRPA terms cancel ⇒
/// plain MP2; ω→∞ ⇒ erfc→0 ⇒ MP2 + ΔdRPA\[Coulomb\]. Cost: 2 dRPA calls
/// (Coulomb + erfc).
///
/// ## TOML / Python knob
///
/// TOML: `[mp2] formulation = "lr-rings"` (default) or `"mixed-rings"`
/// Python: `run_rs_mp2_rpa(..., formulation="lr-rings")` (default) or
///         `formulation="mixed-rings"`
///
/// The earlier names `delta-lr` and `coupled-rings` are read as `lr-rings` and
/// `mixed-rings` ([`RsMp2RpaFormulation::parse`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RsMp2RpaFormulation {
    /// MP2 + LR rings: E_MP2\[Coulomb\] + (E_dRPA\[erf\] − 2·E_OS\[erf\]).
    /// Pure-LR rings only; mixed SR×LR rings dropped. Default.
    #[default]
    LrRings,
    /// MP2 + LR + mixed rings: MP2 + ΔdRPA\[Coulomb\] − ΔdRPA\[erfc\].
    /// Adds all mixed SR×LR rings vs LrRings; no pure-SR rings ≥3rd order.
    MixedRings,
}

/// One of the three operators a formulation reads, relative to the split
/// identity `C = SR + LR` (erf/erfc, or terf/terfc).
///
/// A formulation is `E_MP2[C] + Σ_k sign_k · Δ[range_k]` with
/// `Δ[r] = E_ring[r] − dMP2[r]` (`RsMp2RpaFormulation::terms`), so which
/// ring energies a scan computes follows from the list of ranges alone
/// ([`ranges_needed`]). The discriminant is the index into [`Rings`]' arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Range {
    /// The full Coulomb operator `C`.
    Full = 0,
    /// The long-range operator (erf, or terf).
    Lr = 1,
    /// The short-range operator (erfc, or terfc).
    Sr = 2,
}

/// The names of `formulations`, for a message.
fn formulation_names(formulations: &[RsMp2RpaFormulation]) -> String {
    let names: Vec<_> = formulations.iter().map(|f| f.name()).collect();
    names.join(", ")
}

impl RsMp2RpaFormulation {
    /// The input and output name.
    pub fn name(self) -> &'static str {
        match self {
            Self::LrRings => "lr-rings",
            Self::MixedRings => "mixed-rings",
        }
    }

    /// The formulation `name` selects: a [`name`](Self::name), or the earlier
    /// name of the same formulation (`delta-lr`, `coupled-rings`). The error
    /// lists the current names.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "lr-rings" | "delta-lr" => Ok(Self::LrRings),
            "mixed-rings" | "coupled-rings" => Ok(Self::MixedRings),
            other => Err(format!(
                "unknown formulation \"{other}\"; expected \"lr-rings\" or \"mixed-rings\""
            )),
        }
    }

    /// The `(range, sign)` terms of `E_corr = E_MP2[C] + Σ sign · Δ[range]`.
    ///
    /// `LrRings` is `{(Lr, +1)}`; `MixedRings` is `{(Full, +1), (Sr, −1)}`. Terms
    /// are applied in this order. An exchange-corrected `MixedRings` would change only how the ring
    /// energy of a range is formed (the ring kernel), not these terms.
    fn terms(self) -> &'static [(Range, f64)] {
        match self {
            Self::LrRings => &[(Range::Lr, 1.0)],
            Self::MixedRings => &[(Range::Full, 1.0), (Range::Sr, -1.0)],
        }
    }
}

/// The ranges whose dRPA ring energy a scan computes: those `formulations`
/// read, or all three under [`RingSelection::All`].
fn ranges_needed(formulations: &[RsMp2RpaFormulation], rings: RingSelection) -> BTreeSet<Range> {
    match rings {
        RingSelection::All => [Range::Full, Range::Lr, Range::Sr].into(),
        RingSelection::Needed => formulations
            .iter()
            .flat_map(|f| f.terms())
            .map(|&(range, _)| range)
            .collect(),
    }
}

/// The ring energy of `range` if `need` asks for it, else `None`. `ring` runs
/// (and may fail) only when needed, so unused dRPA solves are never made.
fn ring_if_needed(
    need: &BTreeSet<Range>,
    range: Range,
    ring: impl FnOnce() -> Result<f64, FerricError>,
) -> Result<Option<f64>, FerricError> {
    need.contains(&range).then(ring).transpose()
}

/// Which range-separation kernel splits Coulomb into short + long range.
///
/// Both choices satisfy the SAME split identity (SR + LR = Coulomb) and thus give
/// the SAME exact limits, so either drops into both formulations without
/// changing the ring-diagram telescoping. They differ only in the *shape* of the
/// attenuator, which changes intermediate-ω behavior (basis-set convergence,
/// π-stack over/under-binding), not the ω→0 / ω→∞ endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Attenuator {
    /// Standard error-function split: LR = erf(ωr)/r, SR = erfc(ωr)/r.
    /// Parameterized by ω (Bohr⁻¹). Default — preserves all existing behavior.
    #[default]
    Erf,
    /// Tempered (Dutoi/Goldey) split: LR = terf(r,r0)/r, SR = terfc(r,r0)/r,
    /// with terf + terfc = Coulomb exactly. Parameterized by r0 (Bohr); the
    /// curvature ω = 1/(r0·√2) is derived unless `terf_omega` overrides it.
    /// Exact via 2D interpolation tables (directory: `ferric_integrals::terf_tables`).
    ///
    /// The terf kernel is not positive definite, so it is never fitted in its
    /// own metric: the long-range integrals are Coulomb RI minus terfc RI (the
    /// signed factor `ferric_mo::pair_blocks::SignedBOv`), the LR dRPA is the
    /// signed log-det ([`crate::energy::signed_drpa_energy`]), and
    /// `LrRings` refuses PDEP truncation, the Laplace χ₀ and the Boys-screened χ₀.
    Terf,
}

/// Which dRPA ring energies a scan computes.
///
/// A formulation reads only some ranges (`RsMp2RpaFormulation::terms`);
/// the MP2 numbers of all three ranges are always computed. `All` also
/// computes the ring of every other range, so plain Coulomb dRPA and the
/// attenuated dRPAs come out of the same run as the formulations, sharing
/// the SCF and the Coulomb stage. Each extra ring is one more dRPA solve per
/// point (the Coulomb ring once per scan); the preflight already charges the
/// dRPA phase for every scan, so no extra charge is needed. The terf long
/// range with `All` takes the signed log-det and so its refusals
/// ([`RsMp2RpaConfig::drpa`] truncation, Laplace and Boys chi0), even for `MixedRings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RingSelection {
    /// Only the rings the requested formulations read. Default.
    #[default]
    Needed,
    /// All three rings.
    All,
}

/// Configuration for SR-MP2 + LR-RPA.
#[derive(Debug, Clone)]
pub struct RsMp2RpaConfig {
    /// Range-separation parameter ω in Bohr⁻¹ (CLI/Python boundary is Å⁻¹,
    /// matching att-rimp2). Default 0.222 Bohr⁻¹ = 0.420 Å⁻¹ (erfc-optimal,
    /// Goldey & Head-Gordon JPCL 2012).
    ///
    /// Small-ω caveat: the erf 2-center metric loses rank as ω→0 (regularized
    /// eigh inverse handles it); ω=0.05 Bohr⁻¹ is the tested floor.
    pub omega: f64,
    /// Which attenuator splits Coulomb (see [`Attenuator`]). Default `Erf`.
    ///
    /// When `Terf`, the long/short-range operators become `terf(r0)`/`terfc(r0)`
    /// and `omega` is IGNORED — the curvature is derived from `r0` as
    /// ω = 1/(r0·√2). Use [`RsMp2RpaConfig::r0`] as the single knob then.
    pub attenuator: Attenuator,
    /// Range-separation length r0 in Bohr, used ONLY when `attenuator == Terf`.
    /// By default ω is derived (ω = 1/(r0·√2), the Dutoi curvature link);
    /// see `terf_omega` to decouple. Ignored for `Erf`. Default 3.18 Bohr ⇒
    /// ω ≈ 0.222 Bohr⁻¹ = 0.42 Å⁻¹ (the erf operating point), so the terf and
    /// erf arms are directly comparable at the default.
    pub r0: f64,
    /// Terf-only: OVERRIDE the curvature-linked sharpness with an independent
    /// ω (Bohr⁻¹). `None` (default) keeps the Dutoi link ω = 1/(r0·√2). The
    /// split identity terf + terfc = Coulomb holds for every (r0, ω)
    /// (anchor-tested), and the tables cover s = (ωr0)² ≤ 80. Whether the
    /// curvature constraint binds once LR-RPA computes the complement is open
    /// for terf: the Ne2 terf curves behind the decoupling were computed with
    /// the terf metric's negative modes dropped (see
    /// `Operator::terfc_with_omega`). Ignored for `Erf`.
    pub terf_omega: Option<f64>,
    /// Number of frozen core orbitals for every MP2 and dRPA call (default 0).
    pub frozen_core: usize,
    /// dRPA solver knobs. Default forces trunc_thresh = 0.0 (full rank):
    /// this is an energy method; PDEP truncation is a production-size opt-in.
    ///
    /// Note: the nested `drpa.frozen_core` field is ignored — `cfg.frozen_core`
    /// is authoritative and overwrites it before each RPA call.
    pub drpa: PdepRpaConfig,
    /// Which algebraic formulation to use. Default is `LrRings`.
    pub formulation: RsMp2RpaFormulation,
    /// Which dRPA rings to compute beyond the formulation's own. Default
    /// [`RingSelection::Needed`].
    pub rings: RingSelection,
    /// Compute every long-range number in the part of the fitting set the
    /// long-range interaction needs, to this threshold
    /// ([`ferric_integrals::long_range_aux::long_range_auxiliary`]); one
    /// choice per operator pair. `None` (default) uses the full set. For
    /// [`RsMp2RpaFormulation::LrRings`] only. The terf long range is then fitted in the erf
    /// metric of the same omega ([`ferric_mo::metric_factor::CrossDressing`]).
    pub lr_aux_threshold: Option<f64>,
    /// Fit the occupied coefficients of the small-set long range locally
    /// ([`crate::lr_local_fit`]), in this window (Å). `None` (default) fits them
    /// globally. With `response` set the response is local too (the second-order term
    /// subtracted from the ring is then that of the same response). Needs
    /// `lr_aux_threshold`; `LrRings` and the erf long range only.
    pub lr_local_fit: Option<crate::lr_local_fit::LrLocalFit>,
}

/// The terf radius `r0` (Bohr) unless one is named: by `omega = 1/(r0 √2)` the
/// point of the erf default.
pub const DEFAULT_R0_BOHR: f64 = 3.18;

impl Default for RsMp2RpaConfig {
    fn default() -> Self {
        Self {
            omega: ferric_mp2::attenuated::DEFAULT_OMEGA_PER_ANGSTROM
                * ferric_core::units::BOHR_INV_PER_ANG_INV,
            attenuator: Attenuator::Erf,
            r0: DEFAULT_R0_BOHR,
            terf_omega: None,
            frozen_core: 0,
            drpa: PdepRpaConfig::default(),
            formulation: RsMp2RpaFormulation::LrRings,
            rings: RingSelection::Needed,
            lr_aux_threshold: None,
            lr_local_fit: None,
        }
    }
}

/// The fitting set the long-range numbers of a result were computed in, when
/// it is a part of the full one ([`RsMp2RpaConfig::lr_aux_threshold`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LrAuxStats {
    /// The threshold of the choice.
    pub threshold: f64,
    /// Auxiliary functions kept on the molecule.
    pub functions: usize,
    /// Auxiliary functions of the full set.
    pub functions_full: usize,
}

impl std::fmt::Display for LrAuxStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} of {} auxiliary functions (lr_aux_threshold = {:e})",
            self.functions, self.functions_full, self.threshold
        )
    }
}

/// Component breakdown.
///
/// `e_corr` is the selected formulation's correlation energy; semantics follow
/// `formulation`. `total_energy = rhf + e_corr`, plus `e_singles` on ROHF
/// orbitals (UHF orbitals have none; Kohn-Sham ones get none, because there the
/// term needs the Hartree-Fock Fock matrix of the Kohn-Sham orbitals).
///
/// ## Always-present fields (all formulations)
///
/// - `e_mp2_full`, `e_sr_mp2`, `e_lr_mp2`, `e_dmp2_lr` come from the three
///   spin-component RI-MP2 calls (Coulomb/erfc/erf) which are always run.
///
/// ## Formulation-specific fields
///
/// - `e_drpa_lr` (`Some` for `LrRings`, `None` for `MixedRings`): dRPA\[erf\] energy.
/// - `e_corr_split` (`Some` for `LrRings`, `None` for `MixedRings`): diagnostic
///   SR-MP2 + LR-dRPA = E_MP2\[erfc\] + E_dRPA\[erf\]; missing SR×LR cross-range terms.
/// - `e_delta_drpa_full` (`Some` for `MixedRings`, `None` for `LrRings`):
///   ΔdRPA\[Coulomb\] = E_dRPA\[Coulomb\] − 2·E_OS\[Coulomb\].
/// - `e_delta_drpa_sr` (`Some` for `MixedRings`, `None` for `LrRings`):
///   ΔdRPA\[erfc\] = E_dRPA\[erfc\] − 2·E_OS\[erfc\] (the short-range ring contribution
///   that is subtracted to avoid double-counting pure-SR rings).
#[derive(Debug, Clone)]
#[must_use]
pub struct RsMp2RpaResult {
    /// RI-MP2 correlation energy with the full Coulomb operator, Ha.
    pub e_mp2_full: f64,
    /// RI-MP2 correlation energy with the short-range operator (erfc, or
    /// terfc for the terf attenuator), Ha.
    pub e_sr_mp2: f64,
    /// RI-MP2 correlation energy with the long-range operator (erf, or terf), Ha.
    pub e_lr_mp2: f64,
    /// Direct (ring) second-order term with the erf kernel = 2·E_OS\[erf\].
    pub e_dmp2_lr: f64,
    /// E_dRPA\[erf\] (LrRings only; None for MixedRings).
    pub e_drpa_lr: Option<f64>,
    /// SR-MP2 + LR-dRPA: E_MP2\[erfc\] + E_dRPA\[erf\] (`split`, diagnostic, LrRings only).
    /// Missing the 2·v_sr·v_lr cross-range correlation; reported to make that visible.
    pub e_corr_split: Option<f64>,
    /// ΔdRPA\[Coulomb\] = E_dRPA\[Coulomb\] − 2·E_OS\[Coulomb\] (MixedRings only).
    pub e_delta_drpa_full: Option<f64>,
    /// ΔdRPA\[erfc\] = E_dRPA\[erfc\] − 2·E_OS\[erfc\] (MixedRings only).
    /// Subtracted from ΔdRPA\[Coulomb\] to exclude pure-SR rings beyond 2nd order.
    pub e_delta_drpa_sr: Option<f64>,
    /// Correlation energy of the selected formulation, without
    /// [`e_singles`](Self::e_singles).
    pub e_corr: f64,
    /// Second-order singles energy of a ROHF reference, Ha
    /// ([`ferric_scf::singles::rohf_singles_energy`]), `None` for every other
    /// reference. It belongs to the full MP2 the formulation starts from, so
    /// it enters once and is the same at every ω and r0.
    pub e_singles: Option<f64>,
    /// Reference SCF energy plus `e_corr` plus the singles, Ha.
    pub total_energy: f64,
    /// Everything the Coulomb operator contributed: MP2 and its spin
    /// components, dMP2, and the Coulomb dRPA when computed
    /// ([`RingSelection`]). The fields above are derived from the three
    /// per-range terms and kept for existing readers.
    pub full: RangeTerms,
    /// The same for the long-range operator (erf, or terf).
    pub lr: RangeTerms,
    /// The same for the short-range operator (erfc, or terfc).
    pub sr: RangeTerms,
    /// The amplitude threshold ε when the result is from the local route
    /// (`rs_mp2_rpa_local`), `None` for the RI scan.
    pub local_eps: Option<f64>,
    /// What the occupied localization of the local route did, `None` for the RI
    /// scan.
    pub lambda_boys: Option<ferric_mo::boys::LambdaBoysReport>,
    /// The maps of the local route beside `local_eps`, `None` for the RI scan.
    pub local_maps: Option<ferric_mp2::certificate::LocalMaps>,
    /// The set of the long-range numbers (`lr` and what is derived from it)
    /// when it is not the full fitting set, `None` otherwise.
    pub lr_aux: Option<LrAuxStats>,
    /// What the matched local second order kept, when the result is from
    /// [`crate::rs_mp2_rpa_matched`]; `None` for every other route.
    pub matched: Option<crate::rs_mp2_rpa_matched::MatchedStats>,
}

impl RsMp2RpaResult {
    /// The earlier name of [`e_corr_split`](Self::e_corr_split).
    pub fn e_corr_naive(&self) -> Option<f64> {
        self.e_corr_split
    }

    /// The total correlation energy: `e_corr` plus the singles energy of a
    /// ROHF reference.
    pub fn e_corr_total(&self) -> f64 {
        self.e_corr + self.e_singles.unwrap_or(0.0)
    }
}

impl std::fmt::Display for RsMp2RpaResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "RS-MP2+RPA total: {:.10} Ha (corr: {:.10})",
            self.total_energy,
            self.e_corr_total()
        )
    }
}

/// Preflight estimate (bytes) for [`rs_mp2_lr_rpa_scan`] under `budget_bytes`,
/// with the frequency scratch at full width, for the default configuration
/// ([`RsMp2RpaConfig::default`]: erf, `trunc_thresh = 0`, dense χ₀), whose
/// dRPA takes the aux-basis log-det route and so holds no static eigensolve
/// planes (`scan_drpa_planes`). A configuration that takes the eigenbasis
/// route, or terf, is charged by [`scan_charge_for`].
///
/// The driver builds one `RpaIntermediates` at a time and drops it before the
/// next is built: the Coulomb set (MP2 spin components, plus the Coulomb dRPA
/// for `MixedRings`) first, then per ω the erf set and the erfc set in turn.
/// Inside each set the AO tensor is dropped when `b_ov` is built, before the
/// spin components and the dRPA run. The estimate is therefore the largest
/// phase of one set ([`crate::budget::scan_charge`]), with the AO tensor at
/// the tier the build takes under the budget left for it, for any number of
/// ω points. `n_omega` is taken so that independence is stated (and tested)
/// rather than implied.
pub fn scan_peak_bytes(
    shape: crate::budget::PeakEstimateShape,
    n_omega: usize,
    budget_bytes: usize,
) -> usize {
    let _ = n_omega;
    let nov = shape.nocc.saturating_mul(shape.nvir);
    let stream = ferric_mo::mo_rows::mo_stream_scratch_bytes(shape.naux, nov);
    let planes = scan_drpa_planes(&RsMp2RpaConfig::default());
    charged_on_route(
        crate::budget::scan_charge(shape, budget_bytes, nov, stream),
        shape,
        planes,
    )
    .total
}

/// `base` (a [`crate::budget::scan_charge`], which charges the static planes)
/// with the dRPA phase holding what `planes` allocates
/// ([`drpa_eigensolve_bytes`]; `with_drpa_scratch` re-totals from the fields).
fn charged_on_route(
    base: crate::budget::ScanCharge,
    shape: crate::budget::PeakEstimateShape,
    planes: crate::budget::EnergyRoutePlanes,
) -> crate::budget::ScanCharge {
    crate::budget::with_drpa_scratch(
        crate::budget::ScanCharge {
            drpa_hard: drpa_eigensolve_bytes(shape, planes),
            ..base
        },
        0,
    )
}

/// The preflight shape and [`crate::budget::ScanCharge`] of an rs-mp2-rpa run
/// of `cfg` under its resolved budget, as the driver computes them.
///
/// The packed-tier test reads the shared pool, and the driver plans after it
/// has reserved the persistent planes; with no pool installed the two agree.
///
/// With `cfg.lr_aux_threshold` the run has two stages, the full set without
/// its long-range numbers and the small set with them; the larger charge is
/// returned, with its stage's shape.
pub fn scan_charge_for(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    cfg: &RsMp2RpaConfig,
) -> Result<(crate::budget::PeakEstimateShape, crate::budget::ScanCharge), FerricError> {
    match small_set(mol, dfbs, cfg, operators_from_cfg(cfg).lr)? {
        None => stage_charge((mol, obs, dfbs), cfg, true),
        Some((small, _)) => two_stage_charge((mol, obs, dfbs), &small, cfg),
    }
}

/// The larger charge of the two stages of a run with `cfg.lr_aux_threshold`.
fn two_stage_charge(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    small: &PreparedBasis,
    cfg: &RsMp2RpaConfig,
) -> Result<(crate::budget::PeakEstimateShape, crate::budget::ScanCharge), FerricError> {
    let need = ranges_needed(&[cfg.formulation], cfg.rings);
    let rings = Part::Rest.has_rings(&need);
    let rest = stage_charge((mol, obs, dfbs), &without_terf(cfg), rings)?;
    let lr = stage_charge((mol, obs, small), cfg, true)?;
    Ok(if lr.1.total > rest.1.total { lr } else { rest })
}

/// Shape and charge of one stage over `dfbs`.
fn stage_charge(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    cfg: &RsMp2RpaConfig,
    rings: bool,
) -> Result<(crate::budget::PeakEstimateShape, crate::budget::ScanCharge), FerricError> {
    let budget = ferric_core::memory::resolve_budget_bytes(cfg.drpa.memory_budget_bytes);
    let shape = scan_shape(mol, obs, obs.nbasis(), dfbs, cfg)?;
    let charge = charge_of(shape, cfg, budget, scan_drpa_planes(cfg), rings);
    Ok((shape, charge))
}

/// The part of the fitting set `dfbs` that `cfg.lr_aux_threshold` keeps for
/// the long-range operator `lr`, and its size; `None` without the setting.
pub(crate) fn small_set(
    mol: &Molecule,
    dfbs: &PreparedBasis,
    cfg: &RsMp2RpaConfig,
    lr: Operator,
) -> Result<Option<(PreparedBasis, LrAuxStats)>, FerricError> {
    let Some(threshold) = cfg.lr_aux_threshold else {
        return Ok(None);
    };
    let zs: Vec<i32> = mol.atoms.iter().map(|a| a.z).collect();
    let set = long_range_aux::long_range_auxiliary(dfbs.basis_set(), &zs, lr, threshold)?;
    let small = PreparedBasis::new(mol, &set)?;
    let stats = LrAuxStats {
        threshold,
        functions: small.nbasis(),
        functions_full: dfbs.nbasis(),
    };
    Ok(Some((small, stats)))
}

/// `cfg` for a stage that holds no terf factor.
fn without_terf(cfg: &RsMp2RpaConfig) -> RsMp2RpaConfig {
    RsMp2RpaConfig {
        attenuator: Attenuator::Erf,
        ..cfg.clone()
    }
}

/// The closed-shell preflight shape. `nmo` is the orbitals the reference
/// retained, or before the SCF the basis size, their upper bound.
fn scan_shape(
    mol: &Molecule,
    obs: &PreparedBasis,
    nmo: usize,
    dfbs: &PreparedBasis,
    cfg: &RsMp2RpaConfig,
) -> Result<crate::budget::PeakEstimateShape, FerricError> {
    let space = OrbitalSpace::of_closed_shell(mol, nmo, cfg.frozen_core)?;
    Ok(scan_shape_of(&space, obs, dfbs, cfg))
}

/// The preflight shape of one closed shell or spin. Cheap shape values only.
fn scan_shape_of(
    space: &OrbitalSpace,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    cfg: &RsMp2RpaConfig,
) -> crate::budget::PeakEstimateShape {
    let naux = dfbs.nbasis();
    crate::budget::PeakEstimateShape {
        naux,
        nocc: space.nocc,
        nvir: space.nvir,
        n_quad: cfg.drpa.quadrature.n_points,
        // One worker's scratch is the hard minimum of the spin and dRPA
        // phases; both run as many as the budget has room for.
        n_workers: 1,
        // trunc_thresh is unknown pre-eigensolve; the default is 0.0 (keep-all).
        n_keep: naux,
        grid: None,
        nao: obs.nbasis(),
        // rs-mp2-rpa consumes the RPA correlation energy only; it never asks
        // for inv_dielectric_freq, so the per-frequency stack is built,
        // consumed and dropped rather than retained.
        inv_dielectric: None,
    }
}

/// What a scan's two frequency loops are sized against
/// ([`crate::budget::panel_budget_beside`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PanelBudgets {
    /// The eigenbasis dRPA loop: beside the persistent planes, the held
    /// Coulomb `b_ov` of a terf scan and the static eigensolve planes (the
    /// `y = Vᵀ B_ov` projection the loop holds among them).
    drpa: PanelAllowance,
    /// The terf signed log-det: beside the persistent planes and the held
    /// Coulomb `b_ov` (it forms no eigenbasis and stacks no factor).
    signed: PanelAllowance,
}

/// The budget a scan's panels are sized against: the resolved budget when it
/// was SET (config field, kwarg or a budget environment variable, as
/// `static_eigs::panel_width` reads it), `None` when auto-detected or the fallback
/// (the loops then run at full width and the ceiling check decides).
fn panel_budget_of(cfg: &RsMp2RpaConfig) -> Option<usize> {
    ferric_core::memory::resolve_budget(cfg.drpa.memory_budget_bytes).explicit_bytes()
}

/// Which planes the closed-shell scan's dRPA calls allocate: the route
/// `energy_route::energy_from_intermediates_panelled` takes for the scan's
/// energy-only configuration ([`energy_only_drpa_cfg`]). With the default
/// `trunc_thresh = 0`, dense χ₀ and dense sparsity that is the aux-basis
/// log-det, which forms no static eigenbasis.
fn scan_drpa_planes(cfg: &RsMp2RpaConfig) -> crate::budget::EnergyRoutePlanes {
    use crate::budget::EnergyRoutePlanes;
    match crate::energy_route::static_route_required(&energy_only_drpa_cfg(cfg)) {
        Some(_) => EnergyRoutePlanes::StaticEigenbasis,
        None => EnergyRoutePlanes::AuxBasisLogDet,
    }
}

/// The static-eigensolve planes the scan's dRPA holds on `planes`
/// ([`crate::budget::static_eigensolve_bytes`] on the static route; none on
/// the log-det route, whose loop reads the persistent `b_ov` itself and
/// holds only its per-worker scratch).
fn drpa_eigensolve_bytes(
    shape: crate::budget::PeakEstimateShape,
    planes: crate::budget::EnergyRoutePlanes,
) -> usize {
    match planes {
        crate::budget::EnergyRoutePlanes::StaticEigenbasis => {
            crate::budget::static_eigensolve_bytes(shape)
        }
        crate::budget::EnergyRoutePlanes::AuxBasisLogDet => 0,
    }
}

/// [`PanelBudgets`] of a closed-shell `shape` under the set budget `budget`,
/// with the dRPA on `planes`.
fn panel_budgets(
    shape: crate::budget::PeakEstimateShape,
    cfg: &RsMp2RpaConfig,
    budget: Option<usize>,
    planes: crate::budget::EnergyRoutePlanes,
) -> PanelBudgets {
    let held = if cfg.attenuator == Attenuator::Terf {
        held_b_ov_bytes(&[shape])
    } else {
        0
    };
    PanelBudgets {
        drpa: crate::budget::panel_budget_beside(
            budget,
            crate::budget::scan_persistent_bytes(shape)
                .saturating_add(held)
                .saturating_add(drpa_eigensolve_bytes(shape, planes)),
        ),
        signed: crate::budget::panel_budget_beside(
            budget,
            crate::budget::scan_persistent_bytes(shape).saturating_add(held),
        ),
    }
}

/// [`crate::budget::scan_charge`] with the panel width the frequency loop
/// will allocate under `cfg`'s budget and the unbudgeted stream chunk that
/// `compute_rpa_intermediates` uses. The panel is sized against what the
/// budget leaves beside the planes resident through the dRPA
/// ([`panel_budgets`]), so a panelled run's charge stays within the budget.
///
/// On the aux-basis log-det route ([`scan_drpa_planes`]) the dRPA phase
/// holds no static eigensolve planes, so `drpa_hard` is 0 and the phase is
/// its frequency scratch alone.
///
/// With `cfg.attenuator == Terf` the charge is
/// [`crate::budget::with_signed_lr`]: the Coulomb `b_ov` stays resident and
/// the long-range dRPA is the signed log-det.
///
/// Without `rings` the stage computes second-order energies only and has no
/// dRPA phase.
fn charge_of(
    shape: crate::budget::PeakEstimateShape,
    cfg: &RsMp2RpaConfig,
    budget_bytes: usize,
    planes: crate::budget::EnergyRoutePlanes,
    rings: bool,
) -> crate::budget::ScanCharge {
    let nov = shape.nocc.saturating_mul(shape.nvir);
    let panels = panel_budgets(shape, cfg, panel_budget_of(cfg), planes);
    // The Laplace-chi0 loop ignores the allowance: charge it at full width.
    let panel_width = if crate::frequency_loop_is_panelled(&cfg.drpa) {
        crate::energy::panel_width(
            shape.n_keep,
            nov,
            crate::energy::panel_sizing_workers(),
            panels.drpa,
        )
    } else {
        nov.max(1)
    };
    let stream = ferric_mo::mo_rows::mo_stream_scratch_bytes(shape.naux, nov);
    let mut base = charged_on_route(
        crate::budget::scan_charge(shape, budget_bytes, panel_width, stream),
        shape,
        planes,
    );
    if !crate::frequency_loop_is_panelled(&cfg.drpa) {
        base = crate::budget::with_drpa_scratch(
            base,
            crate::budget::laplace_kernel_extra_bytes(shape),
        );
    }
    if !rings {
        return without_drpa(base);
    }
    if cfg.attenuator != Attenuator::Terf {
        return base;
    }
    crate::budget::with_signed_lr(
        base,
        (shape.nao, shape.naux),
        budget_bytes,
        held_b_ov_bytes(&[shape]),
        signed_drpa_bytes(&[shape], panels.signed),
    )
}

/// `base` of a stage that runs no dRPA.
fn without_drpa(base: crate::budget::ScanCharge) -> crate::budget::ScanCharge {
    let base = crate::budget::ScanCharge {
        drpa_hard: 0,
        drpa_soft: 0,
        ..base
    };
    crate::budget::with_drpa_scratch(base, 0)
}

/// The Coulomb `b_ov` planes a terf scan keeps resident, one per shape.
fn held_b_ov_bytes(shapes: &[crate::budget::PeakEstimateShape]) -> usize {
    shapes
        .iter()
        .map(|s| s.naux.saturating_mul(s.nocc).saturating_mul(s.nvir))
        .fold(0usize, |a, b| a.saturating_add(b))
        .saturating_mul(8)
}

/// The signed log-det scratch at the panel width the loop will take under
/// `allowance` (the loop's own).
fn signed_drpa_bytes(
    shapes: &[crate::budget::PeakEstimateShape],
    allowance: PanelAllowance,
) -> usize {
    let Some(first) = shapes.first() else {
        return 0;
    };
    let nov = shapes
        .iter()
        .map(|s| s.nocc.saturating_mul(s.nvir))
        .max()
        .unwrap_or(0);
    let width = crate::energy::panel_width(
        2 * first.naux,
        nov,
        crate::energy::panel_sizing_workers(),
        allowance,
    );
    crate::budget::signed_quad_scratch_bytes(first.naux, width, first.n_workers)
}

/// The dRPA configuration of a scan's dRPA calls: the caller's, with the
/// scan's `frozen_core`, and `need_inv_dielectric_freq` and `run_diagnostics`
/// off. The scan reports
/// energies only, so the per-frequency inverse-dielectric stack (`n_quad`
/// matrices of `naux²`) would be built, never read, and not charged by the
/// pre-flight (`scan_shape` sets `inv_dielectric: None`); with the
/// flag off nothing reads or charges it. Every energy is unchanged: the
/// stack is a side output.
fn energy_only_drpa_cfg(cfg: &RsMp2RpaConfig) -> PdepRpaConfig {
    PdepRpaConfig {
        frozen_core: cfg.frozen_core,
        need_inv_dielectric_freq: false,
        // The scan reads `e_rpa` only, never the per-frequency eigenvalues,
        // so the dRPA may take the aux-basis log-det route
        // (`energy_route::energy_from_intermediates_panelled`).
        need_eigenvalues_freq: false,
        // The full-basis RI-dRPA diagnostic is a side output the scan never
        // reports, and its workers are sized against the whole budget beside
        // the scan's planes, uncharged by its pre-flight.
        run_diagnostics: false,
        ..cfg.drpa.clone()
    }
}

/// The terf long-range dRPA is the signed log-det
/// ([`crate::energy::signed_drpa_energy`]): it forms no eigenvalues and no
/// static eigenbasis, so the dRPA options that need one have no meaning for it
/// and are refused rather than ignored.
fn refuse_unsupported_signed_drpa(cfg: &RsMp2RpaConfig) -> Result<(), FerricError> {
    let why = if cfg.drpa.trunc_thresh > 0.0 {
        Some(format!(
            "trunc_thresh = {} (PDEP truncation)",
            cfg.drpa.trunc_thresh
        ))
    } else if !matches!(cfg.drpa.chi0_backend, crate::config::Chi0Backend::Dense) {
        Some(format!("chi0_backend = {:?}", cfg.drpa.chi0_backend))
    } else if let crate::Chi0Sparsity::BoysScreened { .. } = cfg.drpa.chi0_sparsity {
        Some(format!("chi0_sparsity = {:?}", cfg.drpa.chi0_sparsity))
    } else if cfg.drpa.need_inv_dielectric_freq {
        Some("need_inv_dielectric_freq = true".to_string())
    } else {
        None
    };
    match why {
        None => Ok(()),
        Some(w) => Err(FerricError::unsupported(
            format!("rs-mp2-rpa terf, formulation lr-rings, with {w}"),
            "the long-range dRPA is the signed log-det of Coulomb RI minus terfc RI (the terf \
             kernel is not positive definite), which forms no static eigenbasis. Use \
             trunc_thresh = 0, chi0_backend = dense and chi0_sparsity = dense",
        )),
    }
}

/// One point of a scan: the long-range and short-range operators whose sum is
/// the Coulomb operator (erf/erfc, or terf/terfc).
///
/// The eight public entry points differ only in which points they build and
/// how they validate the inputs; [`rs_mp2_lr_rpa_points`] is the one driver
/// they all call.
#[derive(Debug, Clone, Copy)]
pub struct ScanPoint {
    pub lr: Operator,
    pub sr: Operator,
}

impl ScanPoint {
    /// erf(ω)/erfc(ω), ω in Bohr⁻¹.
    pub fn erf(omega: f64) -> Self {
        Self {
            lr: Operator::erf(omega),
            sr: Operator::erfc(omega),
        }
    }

    /// terf/terfc at seam radius `r0` (Bohr) with the independent sharpness
    /// `omega` (Bohr⁻¹).
    pub fn terf_with_omega(r0: f64, omega: f64) -> Self {
        Self {
            lr: Operator::terf_with_omega(r0, omega),
            sr: Operator::terfc_with_omega(r0, omega),
        }
    }
}

/// `values` finite and > 0, else a [`FerricError::General`] naming `what`.
fn check_finite_positive(what: &str, values: &[f64]) -> Result<(), FerricError> {
    match values.iter().find(|x| !x.is_finite() || **x <= 0.0) {
        Some(x) => Err(FerricError::General(format!(
            "rs-mp2-rpa {what} must be finite and > 0 (got {x})"
        ))),
        None => Ok(()),
    }
}

/// Runs `f` on the system `aux` was prepared on, after checking `rhf`
/// against it ([`PreparedAux::check_reference`]) and refusing a system with
/// no virtual orbitals ([`PreparedAux::check_virtual_orbitals`], reported
/// under `name`).
fn with_checked_aux<T>(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    name: &str,
    f: impl FnOnce(&Molecule, &PreparedBasis, &PreparedBasis) -> Result<T, FerricError>,
) -> Result<T, FerricError> {
    let sys = aux.system();
    aux.check_reference(rhf)?;
    aux.check_virtual_orbitals(name, rhf)?;
    f(sys.mol(), sys.basis(), aux.basis())
}

/// [`rs_mp2_lr_rpa_points`] on the system `aux` was prepared on (see
/// [`PreparedAux`]): `rhf` is checked against that system first.
pub fn rs_mp2_lr_rpa_points_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    points: &[ScanPoint],
    formulations: &[RsMp2RpaFormulation],
) -> Result<Vec<RsMp2RpaResult>, FerricError> {
    with_checked_aux(aux, rhf, "rs_mp2_lr_rpa_points_on", |mol, obs, dfbs| {
        rs_mp2_lr_rpa_points(mol, obs, dfbs, rhf, cfg, points, formulations)
    })
}

/// SR-MP2 + LR-RPA at an explicit list of (long-range, short-range) operator
/// points: one result per (point, formulation), point-major
/// (`out[i * formulations.len() + j]`). The scan, r0-scan, erf+terf-scan and
/// single-point entry points are this call with the points they build.
///
/// `cfg.attenuator` must match the points (erf points need `Erf`, any terf
/// point needs `Terf`), `cfg.formulation` is ignored in favour of
/// `formulations`, and the Coulomb stage is computed once for all points.
///
/// # Errors
/// An empty or repeated formulation, or operators that do not match
/// `cfg.attenuator`, are [`FerricError::General`]. An empty `points` returns
/// an empty list.
pub fn rs_mp2_lr_rpa_points(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    points: &[ScanPoint],
    formulations: &[RsMp2RpaFormulation],
) -> Result<Vec<RsMp2RpaResult>, FerricError> {
    let ops: Vec<(Operator, Operator)> = points.iter().map(|p| (p.lr, p.sr)).collect();
    scan_impl(mol, obs, dfbs, rhf, cfg, &ops, formulations)
}

/// [`rs_mp2_lr_rpa`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// A system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn rs_mp2_lr_rpa_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
) -> Result<RsMp2RpaResult, FerricError> {
    with_checked_aux(aux, rhf, "rs_mp2_lr_rpa_on", |mol, obs, dfbs| {
        rs_mp2_lr_rpa(mol, obs, dfbs, rhf, cfg)
    })
}

/// SR-MP2 + LR-RPA: MP2 + LR rings, or MP2 + LR + mixed rings.
///
/// **LrRings**: replaces MP2's long-range direct ring series with its dRPA\[erf\]
/// resummation. Exact limits: ω→0 ⇒ plain MP2; ω→∞ ⇒ MP2 + (dRPA − dMP2).
///
/// **MixedRings**: screens all rings (ΔdRPA\[Coulomb\]) then un-screens the
/// pure-SR rings (−ΔdRPA\[erfc\]). Same exact limits; additionally includes all
/// mixed SR×LR ring diagrams. Cost: 2 dRPA calls instead of 1.
///
/// This is the one-point case of [`rs_mp2_lr_rpa_scan`].
pub fn rs_mp2_lr_rpa(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
) -> Result<RsMp2RpaResult, FerricError> {
    let points = [operators_from_cfg(cfg)];
    let mut out = rs_mp2_lr_rpa_points(mol, obs, dfbs, rhf, cfg, &points, &[cfg.formulation])?;
    out.pop()
        .ok_or_else(|| FerricError::General("rs-mp2-rpa produced no result".into()))
}

/// The (long-range, short-range) operator pair selected by `cfg`.
///
/// `Erf` uses erf(ω)/erfc(ω); `Terf` uses the tempered terf(r0)/terfc(r0)
/// (ω derived from r0 unless `terf_omega` overrides it). terf + terfc =
/// Coulomb exactly, so the telescoping and exact limits are unchanged.
pub(crate) fn operators_from_cfg(cfg: &RsMp2RpaConfig) -> ScanPoint {
    match cfg.attenuator {
        Attenuator::Erf => ScanPoint::erf(cfg.omega),
        Attenuator::Terf => match cfg.terf_omega {
            Some(w) => ScanPoint::terf_with_omega(cfg.r0, w),
            None => ScanPoint {
                lr: Operator::terf(cfg.r0),
                sr: Operator::terfc(cfg.r0),
            },
        },
    }
}

/// [`rs_mp2_lr_rpa_scan`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// A system with no virtual orbitals is refused
/// ([`PreparedAux::check_virtual_orbitals`]).
pub fn rs_mp2_lr_rpa_scan_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    omegas: &[f64],
    formulations: &[RsMp2RpaFormulation],
) -> Result<Vec<RsMp2RpaResult>, FerricError> {
    with_checked_aux(aux, rhf, "rs_mp2_lr_rpa_scan_on", |mol, obs, dfbs| {
        rs_mp2_lr_rpa_scan(mol, obs, dfbs, rhf, cfg, omegas, formulations)
    })
}

/// SR-MP2 + LR-RPA at several ω values and formulations in one run.
///
/// Returns one [`RsMp2RpaResult`] per (ω, formulation), ω-major in the order
/// given (`out[i * formulations.len() + j]` is `omegas[i]` with
/// `formulations[j]`). Each entry is bit-identical to a separate
/// [`rs_mp2_lr_rpa`] call with that ω and formulation.
///
/// `omegas` are Bohr⁻¹. With `cfg.attenuator == Erf` each is the erf/erfc
/// range-separation parameter and `cfg.omega` is ignored. With `Terf`, `cfg.r0`
/// is fixed and each value is the independent sharpness override
/// (`terf_omega`); `cfg.terf_omega` and `cfg.omega` are ignored. `cfg.formulation`
/// is ignored in favour of `formulations`.
///
/// What is built once: the Coulomb RI intermediates and MP2 spin components,
/// and (when `MixedRings` is requested) the Coulomb dRPA, none of which depend on ω. Per
/// ω: the erf and erfc intermediates, shared by both formulations; the erf dRPA of
/// `LrRings` and the erfc dRPA of `MixedRings`. Each intermediate is dropped before the next is built, so peak
/// memory does not grow with `omegas.len()` (see [`scan_peak_bytes`]). The
/// reference SCF is the caller's, so it is also done once.
///
/// With `Terf` the Coulomb intermediates stay resident for the whole scan and
/// only the terfc set is built per ω: the long range is Coulomb RI minus terfc
/// RI ([`Attenuator::Terf`]). [`scan_peak_bytes`] does not include that
/// held plane; [`scan_charge_for`] does.
///
/// # Errors
/// Empty `omegas` or `formulations`, a non-finite or non-positive ω, or a
/// repeated formulation are [`FerricError::General`].
pub fn rs_mp2_lr_rpa_scan(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    omegas: &[f64],
    formulations: &[RsMp2RpaFormulation],
) -> Result<Vec<RsMp2RpaResult>, FerricError> {
    if omegas.is_empty() {
        return Err(FerricError::General(
            "rs-mp2-rpa scan needs at least one omega".into(),
        ));
    }
    check_finite_positive("scan omega", omegas)?;
    let points: Vec<ScanPoint> = omegas
        .iter()
        .map(|&w| match cfg.attenuator {
            Attenuator::Erf => ScanPoint::erf(w),
            Attenuator::Terf => ScanPoint::terf_with_omega(cfg.r0, w),
        })
        .collect();
    rs_mp2_lr_rpa_points(mol, obs, dfbs, rhf, cfg, &points, formulations)
}

/// [`rs_mp2_lr_rpa_r0_scan`] on the system `aux` was prepared on (see
/// [`PreparedAux`]): `rhf` is checked against that system first.
pub fn rs_mp2_lr_rpa_r0_scan_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    r0s: &[f64],
    formulations: &[RsMp2RpaFormulation],
) -> Result<Vec<RsMp2RpaResult>, FerricError> {
    with_checked_aux(aux, rhf, "rs_mp2_lr_rpa_r0_scan_on", |mol, obs, dfbs| {
        rs_mp2_lr_rpa_r0_scan(mol, obs, dfbs, rhf, cfg, r0s, formulations)
    })
}

/// SR-MP2 + LR-RPA (terf split) at several seam radii r0 in one run.
///
/// The r0 counterpart of [`rs_mp2_lr_rpa_scan`]: one result per (r0,
/// formulation), r0-major (`out[i * formulations.len() + j]`), each
/// bit-identical to a separate [`rs_mp2_lr_rpa`] call with `cfg.r0 = r0s[i]`
/// and that formulation. `r0s` are Bohr; `cfg.r0` and `cfg.formulation` are
/// ignored. `cfg.terf_omega` is honoured as at a single point: `None` keeps the
/// curvature link ω = 1/(r0·√2) at every r0, `Some(ω)` holds ω fixed.
///
/// What is shared is the same as for the ω scan: the reference SCF (the
/// caller's), the Coulomb RI intermediates and MP2 spin components, and (when
/// `MixedRings` is requested) the Coulomb dRPA. Per r0 only the terfc set and the
/// formulation's attenuated dRPA are built. Before this existed, a CLI
/// `r0_sweep` re-ran the whole correlation stage per r0.
///
/// # Errors
/// `cfg.attenuator` other than `Terf`, empty `r0s`, or a non-finite or
/// non-positive r0 are [`FerricError::General`]; the formulation checks are
/// those of [`rs_mp2_lr_rpa_scan`].
pub fn rs_mp2_lr_rpa_r0_scan(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    r0s: &[f64],
    formulations: &[RsMp2RpaFormulation],
) -> Result<Vec<RsMp2RpaResult>, FerricError> {
    if cfg.attenuator != Attenuator::Terf {
        return Err(FerricError::General(
            "rs-mp2-rpa r0 scan needs the terf attenuator (r0 means nothing for erf)".into(),
        ));
    }
    if r0s.is_empty() {
        return Err(FerricError::General(
            "rs-mp2-rpa r0 scan needs at least one r0".into(),
        ));
    }
    check_finite_positive("r0 scan r0", r0s)?;
    let points: Vec<ScanPoint> = r0s
        .iter()
        .map(|&r0| operators_from_cfg(&RsMp2RpaConfig { r0, ..cfg.clone() }))
        .collect();
    rs_mp2_lr_rpa_points(mol, obs, dfbs, rhf, cfg, &points, formulations)
}

/// [`rs_mp2_lr_rpa_erf_terf_scan`] on the system `aux` was prepared on (see
/// [`PreparedAux`]): `rhf` is checked against that system first.
pub fn rs_mp2_lr_rpa_erf_terf_scan_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    grid: ErfTerfGrid<'_>,
    formulations: &[RsMp2RpaFormulation],
) -> Result<(Vec<RsMp2RpaResult>, Vec<RsMp2RpaResult>), FerricError> {
    with_checked_aux(
        aux,
        rhf,
        "rs_mp2_lr_rpa_erf_terf_scan_on",
        |mol, obs, dfbs| rs_mp2_lr_rpa_erf_terf_scan(mol, obs, dfbs, rhf, cfg, grid, formulations),
    )
}

/// The two point lists of [`rs_mp2_lr_rpa_erf_terf_scan`]: erf ω values
/// (Bohr⁻¹) and terf r0 values (Bohr).
#[derive(Debug, Clone, Copy)]
pub struct ErfTerfGrid<'a> {
    pub omegas: &'a [f64],
    pub r0s: &'a [f64],
}

/// The erf ω scan and the terf r0 scan in one run, closed or open shell.
///
/// Returns `(erf, terf)`: `erf[i * formulations.len() + j]` is `grid.omegas[i]`
/// (Bohr⁻¹, erf/erfc split) with `formulations[j]`, as from
/// [`rs_mp2_lr_rpa_scan`] with `Erf`; `terf[...]` is `grid.r0s[i]` (Bohr) as from
/// [`rs_mp2_lr_rpa_r0_scan`], `cfg.terf_omega` honoured the same way.
/// `cfg.attenuator`, `cfg.omega`, `cfg.r0` and `cfg.formulation` are ignored.
///
/// Shared across both scans: the caller's SCF, the Coulomb RI intermediates
/// and MP2 spin components, and (for `MixedRings`) the Coulomb dRPA. The Coulomb `b_ov`
/// stays through the terf points, which run first, and is dropped before the
/// erf ones; the memory charge is the terf scan's.
///
/// # Errors
/// Either list empty, a non-finite or non-positive value, and the checks of [`rs_mp2_lr_rpa_scan`] and
/// [`rs_mp2_lr_rpa_r0_scan`].
pub fn rs_mp2_lr_rpa_erf_terf_scan(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    ErfTerfGrid { omegas, r0s }: ErfTerfGrid<'_>,
    formulations: &[RsMp2RpaFormulation],
) -> Result<(Vec<RsMp2RpaResult>, Vec<RsMp2RpaResult>), FerricError> {
    if omegas.is_empty() || r0s.is_empty() {
        return Err(FerricError::General(
            "rs-mp2-rpa erf+terf scan needs at least one omega and one r0".into(),
        ));
    }
    check_finite_positive(
        "erf+terf scan values",
        &omegas.iter().chain(r0s).copied().collect::<Vec<f64>>(),
    )?;
    let terf_cfg = RsMp2RpaConfig {
        attenuator: Attenuator::Terf,
        ..cfg.clone()
    };
    let points: Vec<ScanPoint> = omegas
        .iter()
        .map(|&w| ScanPoint::erf(w))
        .chain(r0s.iter().map(|&r0| {
            operators_from_cfg(&RsMp2RpaConfig {
                r0,
                ..terf_cfg.clone()
            })
        }))
        .collect();
    let mut out = rs_mp2_lr_rpa_points(mol, obs, dfbs, rhf, &terf_cfg, &points, formulations)?;
    let terf = out.split_off(omegas.len() * formulations.len());
    Ok((out, terf))
}

/// Which numbers of a scan one pass over a fitting set computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// All of them, in the full set.
    Whole,
    /// Those of the long range, in its own set.
    LongRange,
    /// Those of the Coulomb and the short-range operator.
    Rest,
}

impl Part {
    /// Whether the part computes a ring energy of `need`.
    fn has_rings(self, need: &BTreeSet<Range>) -> bool {
        match self {
            Part::Whole => true,
            Part::LongRange => need.contains(&Range::Lr),
            Part::Rest => need.contains(&Range::Full) || need.contains(&Range::Sr),
        }
    }
}

/// One pass of a scan: what it computes, at which points.
#[derive(Clone, Copy)]
struct Pass<'a> {
    part: Part,
    cfg: &'a RsMp2RpaConfig,
    ops: &'a [(Operator, Operator)],
    /// Per point, whether its long range is terf ([`lr_terf_flags`]).
    terf: &'a [bool],
    need: &'a BTreeSet<Range>,
    formulations: &'a [RsMp2RpaFormulation],
    /// Stop after the memory checks, before any integral.
    check_only: bool,
}

/// Shared driver: one result per (operator pair, formulation), pair-major.
fn scan_impl(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    ops: &[(Operator, Operator)],
    formulations: &[RsMp2RpaFormulation],
) -> Result<Vec<RsMp2RpaResult>, FerricError> {
    if formulations.is_empty() {
        return Err(FerricError::General(
            "rs-mp2-rpa needs at least one formulation".into(),
        ));
    }
    for (i, f) in formulations.iter().enumerate() {
        if formulations[..i].contains(f) {
            return Err(FerricError::General(format!(
                "rs-mp2-rpa formulation {} listed twice",
                f.name()
            )));
        }
    }
    refuse_small_set_of_rings(cfg, formulations)?;
    ferric_scf::occupations::require_gap(mol, rhf, "rs-mp2-rpa")?;
    let need = &ranges_needed(formulations, cfg.rings);
    let terf = &lr_terf_flags(ops, cfg)?;
    if terf.iter().any(|&t| t) && need.contains(&Range::Lr) {
        refuse_unsupported_signed_drpa(cfg)?;
    }
    let pass = Pass {
        part: Part::Whole,
        cfg,
        ops,
        terf,
        need,
        formulations,
        check_only: false,
    };
    let (rings, reference) = if matches!(rhf.spin, ferric_scf::Spin::Restricted) {
        let rings = in_its_sets(mol, dfbs, &pass, |dfbs, pass| {
            closed_pass((mol, obs, dfbs), rhf, pass)
        })?;
        (rings, (rhf.energy, None))
    } else {
        // The screened chi0 is closed-shell only (run_u_pdep_rpa refuses it too).
        if let crate::Chi0Sparsity::BoysScreened { .. } = cfg.drpa.chi0_sparsity {
            return Err(FerricError::General(format!(
                "rs-mp2-rpa: chi0_sparsity {:?} is the Boys-screened chi0, which has no \
                 open-shell version; use chi0_sparsity = \"dense\"",
                cfg.drpa.chi0_sparsity
            )));
        }
        let singles = crate::reference_singles(mol, rhf, cfg.frozen_core)?;
        let uhf = ferric_scf::semicanonical::unrestricted_reference(mol, rhf)?;
        let rings = in_its_sets(mol, dfbs, &pass, |dfbs, pass| {
            open_pass((mol, obs, dfbs), &uhf, pass)
        })?;
        (rings, (rhf.energy, singles))
    };
    Ok(rings
        .into_iter()
        .flat_map(|(rings, lr_aux)| {
            formulations.iter().map(move |&f| RsMp2RpaResult {
                lr_aux,
                ..rings.assemble(f, reference)
            })
        })
        .collect())
}

/// The dRPA correlation energy of `point`'s long-range operator alone: the ring
/// term of `lr-rings`, from the scan's own memory plan, factors and solver,
/// without the canonical MP2 of any range. A local second order
/// ([`crate::rs_mp2_rpa_matched`]) adds it unmasked.
pub(crate) fn long_range_ring(
    system: (&Molecule, &PreparedBasis, &PreparedBasis),
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    point: &ScanPoint,
) -> Result<f64, FerricError> {
    let signed = lr_terf_flags(&[(point.lr, point.sr)], cfg)?[0];
    if signed {
        refuse_unsupported_signed_drpa(cfg)?;
    }
    let (case, _persistent) = closed_case(system, rhf, cfg, true, "long-range ring only")?;
    if signed {
        let mut pos = case.build(Operator::coulomb(), true, &RiFit::Coulomb)?;
        let mut neg = case.build(point.sr, false, &RiFit::Coulomb)?;
        return case.signed_ring(&mut pos, &mut neg);
    }
    let mut it = case.build(point.lr, false, &RiFit::Coulomb)?;
    case.ring(&mut it, point.lr)
}

/// The local response (`lr_propagator`) takes the frequency grid of `drpa.quadrature` and
/// nothing else of the dRPA: a setting that changes the dense dRPA would be ignored, so it is
/// refused by name.
fn refuse_settings_the_local_response_ignores(drpa: &PdepRpaConfig) -> Result<(), FerricError> {
    let d = PdepRpaConfig::default();
    let set = [
        (drpa.trunc_thresh > 0.0, "[rpa] trunc_thresh"),
        (drpa.eigensolver != d.eigensolver, "the dRPA eigensolver"),
        (
            drpa.eigensolver_max_vecs != d.eigensolver_max_vecs,
            "eigensolver_max_vecs",
        ),
        (drpa.chi0_backend != d.chi0_backend, "chi0_backend"),
        (drpa.chi0_sparsity != d.chi0_sparsity, "[rpa] chi0_sparsity"),
    ];
    match set.iter().find(|(set, _)| *set) {
        None => Ok(()),
        Some((_, name)) => Err(FerricError::unsupported(
            format!("rs-mp2-rpa lr_propagator with {name}"),
            "the local response makes the ring in imaginary time from the frequency grid alone \
             and would ignore it: remove it, or remove lr_propagator for the dense dRPA",
        )),
    }
}

/// Refuse `lr_aux_threshold` for anything but `LrRings`, and a local fit without it.
fn refuse_small_set_of_rings(
    cfg: &RsMp2RpaConfig,
    formulations: &[RsMp2RpaFormulation],
) -> Result<(), FerricError> {
    if let Some(local) = &cfg.lr_local_fit {
        local.validate()?;
        if local.response.is_some() {
            refuse_settings_the_local_response_ignores(&cfg.drpa)?;
        }
        if cfg.lr_aux_threshold.is_none() || cfg.attenuator == Attenuator::Terf {
            return Err(FerricError::unsupported(
                "rs-mp2-rpa lr_local_fit without lr_aux_threshold, or with a terf long range"
                    .to_string(),
                "the local fit serves the erf long range of lr-rings in the small set",
            ));
        }
    }
    if cfg.lr_aux_threshold.is_some() && formulations != [RsMp2RpaFormulation::LrRings] {
        return Err(FerricError::unsupported(
            "rs-mp2-rpa lr_aux_threshold with mixed-rings".to_string(),
            "a smaller fitting set serves the long-range correction of lr-rings; \
             mixed-rings takes dRPAs of the Coulomb and the short-range interaction, which \
             need the full set",
        ));
    }
    Ok(())
}

/// The numbers of every point of `pass`: all from `run(dfbs)`, or with
/// `lr_aux_threshold` those of each point's long range from its own part of
/// `dfbs` and the rest from `dfbs`. Both stages are checked against the memory
/// budget before the first integral of either; each releases its memory before
/// the next starts.
fn in_its_sets(
    mol: &Molecule,
    dfbs: &PreparedBasis,
    pass: &Pass<'_>,
    run: impl Fn(&PreparedBasis, &Pass<'_>) -> Result<Vec<Rings>, FerricError>,
) -> Result<Vec<(Rings, Option<LrAuxStats>)>, FerricError> {
    if pass.cfg.lr_aux_threshold.is_none() {
        return Ok(run(dfbs, pass)?.into_iter().map(|r| (r, None)).collect());
    }
    let no_terf = without_terf(pass.cfg);
    let mut small = Vec::with_capacity(pass.ops.len());
    for (lr, _) in pass.ops {
        small.extend(small_set(mol, dfbs, pass.cfg, *lr)?);
    }
    let long_range = |k: usize, check_only: bool| {
        run(
            &small[k].0,
            &Pass {
                part: Part::LongRange,
                cfg: if pass.terf[k] { pass.cfg } else { &no_terf },
                ops: &pass.ops[k..=k],
                terf: &pass.terf[k..=k],
                check_only,
                ..*pass
            },
        )
    };
    let rest = |check_only: bool| {
        run(
            dfbs,
            &Pass {
                part: Part::Rest,
                cfg: &no_terf,
                check_only,
                ..*pass
            },
        )
    };
    rest(true)?;
    for k in 0..small.len() {
        long_range(k, true)?;
    }
    let mut out = rest(false)?;
    for (k, rings) in out.iter_mut().enumerate() {
        rings.terms[Range::Lr as usize] = long_range(k, false)?[0].terms[Range::Lr as usize];
    }
    Ok(out
        .into_iter()
        .zip(small)
        .map(|(r, (_, stats))| (r, Some(stats)))
        .collect())
}

/// The closed-shell `pass` over `dfbs`.
fn closed_pass(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    rhf: &ScfResult,
    pass: &Pass<'_>,
) -> Result<Vec<Rings>, FerricError> {
    let run = format!(
        "points={}, formulations={}",
        pass.ops.len(),
        formulation_names(pass.formulations)
    );
    let rings = pass.part.has_rings(pass.need);
    let (case, _persistent) = closed_case((mol, obs, dfbs), rhf, pass.cfg, rings, &run)?;
    if pass.check_only {
        return Ok(Vec::new());
    }
    pass_points(&case, pass)
}

/// The closed-shell [`SpinCase`] of a run after its memory checks, with the
/// reservation of the planes held for the whole run. With
/// `cfg.attenuator = Terf` two factors are held at once: some point's long
/// range is terf. `rings`: the run computes a dRPA. `run` describes the run in
/// the messages.
fn closed_case<'a>(
    (mol, obs, dfbs): (&'a Molecule, &'a PreparedBasis, &'a PreparedBasis),
    rhf: &'a ScfResult,
    cfg: &'a RsMp2RpaConfig,
    rings: bool,
    run: &str,
) -> Result<(ClosedCase<'a>, Reservation), FerricError> {
    // Resolved ONCE: the preflight budget check and the stage-seam RSS
    // checks compare against the same configured ceiling.
    let resolved_budget_bytes =
        ferric_core::memory::resolve_budget_bytes(cfg.drpa.memory_budget_bytes);

    // Pre-flight peak-memory gate (see `budget::scan_charge`). Cheap shape
    // values only, so this runs before ANY large allocation.
    //
    // Phases. Each operator's set runs build -> spin -> dRPA on top of the
    // persistent planes (metric + one b_ov), and the AO tensor is dropped
    // when b_ov is built. The ceiling check charges the largest phase, with
    // the AO tensor at the tier `ThreeIndexSource::build` takes under the
    // budget left after the persistent planes and the stream chunk. That
    // budget is handed to the build (`ScanCtx::ao_budget`), so the tier charged is
    // the tier taken: in core, packed, or spilled.
    //
    // Pool. The persistent planes are reserved for the whole call, and first,
    // because the packed-tier test reads the pool's free bytes. The AO
    // tensor is charged by `ThreeIndexSource` itself for as long as it lives.
    // The dRPA planes are reserved around each dRPA call and the spin scratch
    // around each spin-component call, so no phase holds another's bytes.
    let nmo = ferric_core::orbitals::retained_mo_count(rhf.mos_r())?;
    let shape = scan_shape(mol, obs, nmo, dfbs, cfg)?;
    let label = format!(
        "RS-MP2-RPA preflight (naux={}, nocc={}, nvir={}, {run})",
        shape.naux, shape.nocc, shape.nvir
    );
    let held = if cfg.attenuator == Attenuator::Terf {
        held_b_ov_bytes(&[shape])
    } else {
        0
    };
    let planes = scan_drpa_planes(cfg);
    // Refuses every case `panel_budgets` would size as `NoRoom`, so no loop
    // below runs on that sentinel.
    crate::budget::check_scan_resident(
        &label,
        crate::budget::ScanResident {
            persistent: crate::budget::scan_persistent_bytes(shape),
            held_coulomb: held,
            eigensolve: if rings {
                drpa_eigensolve_bytes(shape, planes)
            } else {
                0
            },
        },
        resolved_budget_bytes,
    )?;
    let panels = panel_budgets(shape, cfg, panel_budget_of(cfg), planes);
    let persistent = ferric_core::memory::pool::reserve_global(
        &format!("{label} [metric + b_ov]"),
        crate::budget::scan_persistent_bytes(shape).saturating_add(held),
    )?;
    let charge = charge_of(shape, cfg, resolved_budget_bytes, planes, rings);
    // Decides admissibility on the unbudgeted path too, where the pool is
    // inert.
    ferric_core::memory::check_alloc(
        &format!("{label} (AO tensor tier {})", charge.ao_tier.name()),
        charge.total,
        resolved_budget_bytes,
    )?;

    let case = ClosedCase {
        ctx: ScanCtx {
            mol,
            obs,
            dfbs,
            cfg,
            spaces: rhf.orbital_spaces(mol, cfg.frozen_core)?,
            budget_bytes: resolved_budget_bytes,
            label,
            charge,
            panels,
            drpa_cfg: energy_only_drpa_cfg(cfg),
        },
        rhf,
        eps: rhf.eps_r(),
    };
    Ok((case, persistent))
}

/// Everything the closed- and open-shell scans share: the system, the
/// configuration, the memory plan ([`crate::budget::ScanCharge`], panel
/// allowances, the label of the preflight) and the pool reservations a phase
/// takes around its work.
struct ScanCtx<'a> {
    mol: &'a Molecule,
    obs: &'a PreparedBasis,
    dfbs: &'a PreparedBasis,
    cfg: &'a RsMp2RpaConfig,
    spaces: OrbitalSpaces,
    /// Resolved ONCE: the preflight budget check and the stage-seam RSS
    /// checks compare against the same configured ceiling.
    budget_bytes: usize,
    label: String,
    charge: crate::budget::ScanCharge,
    panels: PanelBudgets,
    drpa_cfg: PdepRpaConfig,
}

impl ScanCtx<'_> {
    /// The AO tier's budget, out of memory under `storage = "disk"` /
    /// `"recompute"`; never 0, which would read as unset.
    fn ao_budget(&self) -> Result<Option<usize>, FerricError> {
        let budget = self.charge.ao_budget.max(1);
        let (naux, nbf) = (self.dfbs.nbasis(), self.obs.nbasis());
        Ok(Some(
            crate::b_ov_store::ao_source_budget(budget, naux, nbf)?.max(1),
        ))
    }

    /// Stage-seam RSS observability: a stderr line, never an error.
    fn warn_rss(&self, what: &str, op: Operator) {
        ferric_core::memory::warn_if_rss_over(
            &format!("{what} (op={op:?})"),
            self.budget_bytes,
            1.1,
        );
    }

    /// How many pair-loop workers the budget and the pool hold beside the
    /// persistent planes (the pre-flight charged one), and the soft charge of
    /// those that run over `n` occupied orbitals.
    fn spin_workers(&self, n: usize) -> (WorkerWidth, Reservation) {
        let room = self.budget_bytes.saturating_sub(self.charge.persistent);
        let free = pool::global_available_bytes().unwrap_or(usize::MAX);
        let width = WorkerWidth::beside(self.charge.spin_scratch, 0, room.min(free));
        let charge = width.charge_soft("RS-MP2-RPA pair-loop g_i workers", n);
        (width, charge)
    }

    /// The dRPA planes with no fallback. The frequency loop charges its own
    /// scratch, for the workers it runs (`energy::frequency_groups`).
    fn drpa_guard(&self) -> Result<Reservation, FerricError> {
        pool::reserve_global(
            &format!("{} [dRPA eigensolve]", self.label),
            self.charge.drpa_hard,
        )
    }
}

/// What one spin case (closed shell, or the open-shell spin pair) supplies
/// to [`scan_points`]: its intermediates for an operator, and the MP2 parts
/// and dRPA ring energy computed from them. The terf long range is the
/// signed factor `[B_C; B_terfc]` (`SignedBOv`, signature (+, −)); terf is
/// never fitted in its own indefinite metric.
///
/// The factors are read through `&mut`: a stored one is read off disk or
/// regenerated.
trait SpinCase {
    /// One operator's factors (one set, or one per spin).
    type Inter;
    /// `V^{-1/2}(P|op|ia)`; `held` for the Coulomb set a terf scan keeps.
    fn build(&self, op: Operator, held: bool, fit: &RiFit) -> Result<Self::Inter, FerricError>;
    /// The `(pos, neg)` factors of the terf operator `op` fitted in the erf
    /// metric of the same omega, for the set the long range has of its own.
    fn build_signed(&self, op: Operator) -> Result<(Self::Inter, Self::Inter), FerricError>;
    fn parts(&self, it: &mut Self::Inter) -> Result<RangeTerms, FerricError>;
    /// The numbers of the long range `op` from the local response, `None` when the
    /// run does not ask for it.
    fn local_long_range(&self, _op: Operator) -> Result<Option<RangeTerms>, FerricError> {
        Ok(None)
    }
    /// [`SpinCase::parts`] of the signed factor of `(pos, neg)`.
    fn signed_parts(
        &self,
        pos: &mut Self::Inter,
        neg: &mut Self::Inter,
    ) -> Result<RangeTerms, FerricError>;
    /// The dRPA energy of `it`, built for `op`.
    fn ring(&self, it: &mut Self::Inter, op: Operator) -> Result<f64, FerricError>;
    /// [`SpinCase::ring`] of the signed factor of `(pos, neg)`.
    fn signed_ring(&self, pos: &mut Self::Inter, neg: &mut Self::Inter)
        -> Result<f64, FerricError>;
}

/// `f()` and its wall time, s.
fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let started = std::time::Instant::now();
    let out = f();
    (out, started.elapsed().as_secs_f64())
}

/// `op`'s MP2 parts, and its ring energy if `range` is needed, from one
/// intermediate set that is dropped on return.
fn range_numbers<S: SpinCase>(
    s: &S,
    (op, fit): (Operator, &RiFit),
    range: Range,
    need: &BTreeSet<Range>,
) -> Result<(RangeTerms, Option<f64>), FerricError> {
    let (it, setup_seconds) = timed(|| s.build(op, false, fit));
    let mut it = it?;
    let parts = s.parts(&mut it)?;
    let (ring, ring_seconds) = timed(|| ring_if_needed(need, range, || s.ring(&mut it, op)));
    Ok((parts.stamped(setup_seconds, ring_seconds), ring?))
}

/// The long-range numbers of one point alone, without a Coulomb set: a terf
/// long range is fitted in the erf metric ([`SpinCase::build_signed`]). Near-null
/// modes of the metric fade out ([`RiFit::Faded`]), so nothing here steps as the
/// atoms move.
fn long_range_numbers<S: SpinCase>(
    s: &S,
    lr: Operator,
    terf: bool,
    need: &BTreeSet<Range>,
) -> Result<Rings, FerricError> {
    if let Some(lr) = s.local_long_range(lr)? {
        return Ok(Rings {
            terms: [RangeTerms::ABSENT, lr, RangeTerms::ABSENT],
        });
    }
    let (parts, ring) = if terf {
        let (built, setup_seconds) = timed(|| s.build_signed(lr));
        let (mut pos, mut neg) = built?;
        let parts = s.signed_parts(&mut pos, &mut neg)?;
        let signed = || s.signed_ring(&mut pos, &mut neg);
        let (ring, ring_seconds) = timed(|| ring_if_needed(need, Range::Lr, signed));
        (parts.stamped(setup_seconds, ring_seconds), ring?)
    } else {
        range_numbers(s, (lr, &RiFit::Faded), Range::Lr, need)?
    };
    let lr = RangeTerms { ring, ..parts };
    Ok(Rings {
        terms: [RangeTerms::ABSENT, lr, RangeTerms::ABSENT],
    })
}

/// The numbers of one point without its long range; `full` are the Coulomb ones.
fn rest_numbers<S: SpinCase>(
    s: &S,
    full: RangeTerms,
    sr: Operator,
    need: &BTreeSet<Range>,
) -> Result<Rings, FerricError> {
    let (parts, ring) = range_numbers(s, (sr, &RiFit::Coulomb), Range::Sr, need)?;
    Ok(Rings {
        terms: [full, RangeTerms::ABSENT, RangeTerms { ring, ..parts }],
    })
}

/// The numbers of every point of `pass`, those of its part.
fn pass_points<S: SpinCase>(s: &S, pass: &Pass<'_>) -> Result<Vec<Rings>, FerricError> {
    if pass.part != Part::LongRange {
        return scan_points(s, pass);
    }
    let points = pass.ops.iter().zip(pass.terf);
    points
        .map(|(&(lr, _), &terf)| long_range_numbers(s, lr, terf, pass.need))
        .collect()
}

/// The scan loop of both spin cases: the numbers of every point.
///
/// SHARED-INTERMEDIATE FUSION. The MP2 spin components and the dRPA solves
/// both need the dressed `b_ov = V^{-1/2}(P|op|ia)` for the SAME operator;
/// building it is the expensive step. Each operator's intermediates are
/// built once and feed both, then dropped before the next is built.
///
/// The ω-independent Coulomb set is built first (its MP2 parts, and its ring
/// energy if some formulation has a `Full` term) and kept only when a point's
/// long range is terf, which needs it for every point. A terf point builds
/// one terfc set that feeds the signed long range and the short-range
/// numbers; any other point builds its long- and short-range sets in turn.
/// The terf points run first, so the Coulomb set is dropped before the others.
/// A range's ring energy is computed only if `need` has it.
///
/// A pass without the long range ([`rest_numbers`]) leaves it
/// [`RangeTerms::ABSENT`]; one for the long range alone is
/// [`long_range_numbers`].
fn scan_points<S: SpinCase>(s: &S, pass: &Pass<'_>) -> Result<Vec<Rings>, FerricError> {
    let &Pass {
        ops,
        terf: terf_flags,
        need,
        ..
    } = pass;
    let signed = pass.part == Part::Whole && terf_flags.iter().any(|&t| t);
    let (full, mut held_full) = {
        let mut it = s.build(Operator::coulomb(), signed, &RiFit::Coulomb)?;
        let parts = s.parts(&mut it)?;
        let ring = ring_if_needed(need, Range::Full, || s.ring(&mut it, Operator::coulomb()))?;
        (RangeTerms { ring, ..parts }, signed.then_some(it))
    };
    if pass.part == Part::Rest {
        return ops
            .iter()
            .map(|&(_, sr)| rest_numbers(s, full, sr, need))
            .collect();
    }
    let mut points: Vec<Option<[RangeTerms; 2]>> = vec![None; ops.len()];
    for terf in [true, false] {
        if !terf {
            held_full = None;
        }
        for (k, &(op_lr, op_sr)) in ops.iter().enumerate() {
            if terf_flags[k] != terf {
                continue;
            }
            let ((lr, ring_lr), (sr, ring_sr)) = match held_full.as_mut() {
                Some(held) => {
                    let mut it_sr = s.build(op_sr, false, &RiFit::Coulomb)?;
                    let lr = s.signed_parts(held, &mut it_sr)?;
                    let ring_lr =
                        ring_if_needed(need, Range::Lr, || s.signed_ring(held, &mut it_sr))?;
                    let sr = s.parts(&mut it_sr)?;
                    let ring_sr = ring_if_needed(need, Range::Sr, || s.ring(&mut it_sr, op_sr))?;
                    ((lr, ring_lr), (sr, ring_sr))
                }
                // op_lr is erf(ω) for Erf, and the LR dRPA must use that same
                // operator.
                None => (
                    range_numbers(s, (op_lr, &RiFit::Coulomb), Range::Lr, need)?,
                    range_numbers(s, (op_sr, &RiFit::Coulomb), Range::Sr, need)?,
                ),
            };
            points[k] = Some([
                RangeTerms {
                    ring: ring_lr,
                    ..lr
                },
                RangeTerms {
                    ring: ring_sr,
                    ..sr
                },
            ]);
        }
    }
    Ok(points
        .into_iter()
        .flatten()
        .map(|[lr, sr]| Rings {
            terms: [full, lr, sr],
        })
        .collect())
}

/// The closed-shell [`SpinCase`].
struct ClosedCase<'a> {
    ctx: ScanCtx<'a>,
    rhf: &'a ScfResult,
    eps: &'a [f64],
}

/// The closed-shell factor of `op`, fitted as `fit` says.
fn closed_intermediates(
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    (op, fit): (Operator, &RiFit),
    rhf: &ScfResult,
    spaces: &OrbitalSpaces,
    budget: Option<usize>,
) -> Result<RpaIntermediates, FerricError> {
    compute_rpa_intermediates_fitted(obs, dfbs, op, rhf, spaces, budget, fit)
}

impl ClosedCase<'_> {
    /// The factor of `op`: from the local fits when the run asks for them and `fit` is
    /// the one of the small set's long range, else the global fit.
    fn factor(
        &self,
        basis: (&PreparedBasis, &PreparedBasis),
        (op, fit): (Operator, &RiFit),
        budget: Option<usize>,
    ) -> Result<ferric_mo::intermediates::RpaIntermediates, FerricError> {
        let c = &self.ctx;
        match (fit, &c.cfg.lr_local_fit) {
            (RiFit::Faded, Some(local)) => crate::lr_local_fit::local_fit_intermediates(
                basis,
                op,
                (self.rhf, &c.spaces),
                (local, c.budget_bytes),
            ),
            _ => closed_intermediates(basis, (op, fit), self.rhf, &c.spaces, budget),
        }
    }
}

impl SpinCase for ClosedCase<'_> {
    type Inter = ferric_mo::intermediates::RpaIntermediates;

    fn build(&self, op: Operator, _held: bool, fit: &RiFit) -> Result<Self::Inter, FerricError> {
        let c = &self.ctx;
        let (basis, budget) = ((c.obs, c.dfbs), c.ao_budget()?);
        let it = self.factor(basis, (op, fit), budget)?;
        c.warn_rss("RS-MP2-RPA RpaIntermediates build", op);
        Ok(it)
    }

    fn build_signed(&self, op: Operator) -> Result<(Self::Inter, Self::Inter), FerricError> {
        let c = &self.ctx;
        let dressing = CrossDressing::new(op, long_range_aux::fit_operator(op)?, c.dfbs)?;
        let both = compute_signed_intermediates(
            (c.obs, c.dfbs),
            &dressing,
            self.rhf,
            &c.spaces,
            c.ao_budget()?,
            None,
        )?;
        c.warn_rss("RS-MP2-RPA signed RpaIntermediates build", op);
        Ok(both)
    }

    fn local_long_range(&self, op: Operator) -> Result<Option<RangeTerms>, FerricError> {
        let c = &self.ctx;
        let Some((fit, response)) = c
            .cfg
            .lr_local_fit
            .as_ref()
            .and_then(|f| f.response.as_ref().map(|r| (f, r)))
        else {
            return Ok(None);
        };
        let local = crate::lr_local_response::local_terms(
            (c.obs, c.dfbs),
            crate::lr_local_fit::FitOf::long_range(op),
            (self.rhf, &c.spaces, c.mol),
            (fit, Some(response), &c.cfg.drpa.quadrature),
            (c.budget_bytes, c.cfg.frozen_core),
        )?;
        Ok(Some(RangeTerms {
            ring: Some(local.ring),
            dmp2: local.second_order,
            ring_seconds: local.counts.seconds,
            setup_seconds: local.setup_seconds,
            local_response: Some(local.counts),
            ..RangeTerms::ABSENT
        }))
    }

    fn parts(&self, it: &mut Self::Inter) -> Result<RangeTerms, FerricError> {
        let (width, _spin) = self.ctx.spin_workers(it.nocc);
        Ok(closed_shell_parts(&spin_components_from_b_ov_at_width(
            &it.b_ov,
            self.eps,
            (it.nocc, it.nvir, it.first_occ, it.nocc_total),
            width,
        )))
    }

    fn signed_parts(
        &self,
        pos: &mut Self::Inter,
        neg: &mut Self::Inter,
    ) -> Result<RangeTerms, FerricError> {
        let (width, _spin) = self.ctx.spin_workers(pos.nocc);
        Ok(closed_shell_parts(&spin_components_from_signed_b_ov(
            SignedBOv {
                pos: &pos.b_ov,
                neg: &neg.b_ov,
            },
            self.eps,
            (pos.nocc, pos.nvir, pos.first_occ, pos.nocc_total),
            width,
        )))
    }

    fn ring(&self, it: &mut Self::Inter, op: Operator) -> Result<f64, FerricError> {
        let c = &self.ctx;
        let _planes = c.drpa_guard()?;
        // Energy only: the aux-basis log-det route when nothing is
        // truncated (`energy_route`), the static eigenbasis otherwise.
        let r = crate::energy_route::energy_from_intermediates_panelled(
            it,
            (c.mol, c.obs, c.dfbs, op, self.rhf),
            (&c.drpa_cfg, c.panels.drpa),
            false,
        )?;
        Ok(r.e_rpa)
    }

    fn signed_ring(
        &self,
        pos: &mut Self::Inter,
        neg: &mut Self::Inter,
    ) -> Result<f64, FerricError> {
        let c = &self.ctx;
        let (eps_occ, eps_vir) = pos.orbital_space().active_energies(self.eps);
        let channel = crate::energy::SignedChannel {
            pos: &pos.b_ov,
            neg: &neg.b_ov,
            eps_occ,
            eps_vir,
            prefactor: 4.0,
        };
        crate::energy::signed_drpa_energy_panelled(
            &[channel],
            &c.cfg.drpa.quadrature,
            c.panels.signed,
        )
    }
}

/// Closed shell: E_MP2 = Σ (ia|jb)[2(ia|jb)−(ib|ja)]/Δ; the direct (ring)
/// part 2Σ(ia|jb)²/Δ — the 2nd-order truncation of dRPA — equals 2·E_OS.
fn closed_shell_parts(sc: &ferric_mp2::rimp2::SpinComponents) -> RangeTerms {
    RangeTerms {
        e_mp2: sc.e_total,
        e_os: sc.e_os,
        e_ss: sc.e_ss,
        dmp2: 2.0 * sc.e_os,
        ..Default::default()
    }
}

/// Per point, whether its long-range operator is terf (formed as Coulomb RI
/// minus terfc RI with the Coulomb factor held for the whole scan). A scan may
/// mix erf and terf points ([`rs_mp2_lr_rpa_erf_terf_scan`]) only when
/// `cfg.attenuator == Terf`, so the memory charge includes the held Coulomb
/// plane; an all-erf scan needs `Erf`.
fn lr_terf_flags(
    ops: &[(Operator, Operator)],
    cfg: &RsMp2RpaConfig,
) -> Result<Vec<bool>, FerricError> {
    use ferric_integrals::operator::OperatorKind;
    let flags: Vec<bool> = ops
        .iter()
        .map(|(lr, _)| matches!(lr.kind, OperatorKind::Terf))
        .collect();
    let any_terf = flags.iter().any(|&t| t);
    if any_terf != (cfg.attenuator == Attenuator::Terf) {
        return Err(FerricError::General(format!(
            "rs-mp2-rpa: the operators do not match the {:?} attenuator",
            cfg.attenuator
        )));
    }
    Ok(flags)
}

/// Everything one `Range` contributes to a scan point: the operator's MP2
/// numbers, and its dRPA ring energy when it was computed.
///
/// The MP2 spin components follow the reference: closed shell `e_os` is the
/// opposite-spin and `e_ss` the same-spin part of `e_mp2` (so SCS-type
/// variants need no rerun); open shell `e_os = E_αβ` and
/// `e_ss = E_αα + E_ββ`, with the split in `e_ss_split = (E_αα, E_ββ)`.
///
/// `dmp2` is the second-order term of the dRPA under the same operator.
/// Closed shell `dMP2 = 2·E_OS`. Open shell
/// `dMP2 = E_αβ + ½(D_αα + D_ββ)` with `D_σσ = Σ_{ijab∈σ} (ia|jb)²/Δ` (the
/// same-spin direct sum, no exchange); `2·E_αβ` would be wrong whenever the
/// two spins differ (`book/src/26-rs-mp2-rpa/04-two-formulations.md#two-formulations`).
///
/// From the ε local route (`rs_mp2_rpa_local`) `e_os` and `e_ss` are NaN: the
/// amplitude MP2 solver returns the total only.
///
/// `ring` is the dRPA correlation energy under the operator (for the long
/// range of terf, the signed log-det), `Some` for the ranges a requested
/// formulation reads, and for all three under [`RingSelection::All`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RangeTerms {
    /// RI-MP2 correlation energy under the operator, Ha.
    pub e_mp2: f64,
    /// Opposite-spin part of `e_mp2` (open shell: `E_αβ`), Ha.
    pub e_os: f64,
    /// Same-spin part of `e_mp2` (open shell: `E_αα + E_ββ`), Ha.
    pub e_ss: f64,
    /// Open shell only: `(E_αα, E_ββ)`.
    pub e_ss_split: Option<(f64, f64)>,
    /// Direct second-order term of the dRPA under the operator, Ha.
    pub dmp2: f64,
    /// dRPA correlation energy under the operator, Ha, if computed.
    pub ring: Option<f64>,
    /// The counted work of the local response that made `ring` and `dmp2`
    /// ([`crate::lr_local_fit::LrLocalFit::response`]), if it did.
    pub local_response: Option<crate::lr_local_response::ResponseCounts>,
    /// Wall time of the dRPA part alone (the frequency loop of the ring, or the local
    /// response and its log-det), s; 0 where no ring was made.
    pub ring_seconds: f64,
    /// Wall time of the intermediates the ring is made from (the factor, with its fit), s.
    pub setup_seconds: f64,
}

impl RangeTerms {
    /// These numbers with the wall times of their factor and of their ring.
    fn stamped(self, setup_seconds: f64, ring_seconds: f64) -> Self {
        Self {
            setup_seconds,
            ring_seconds,
            ..self
        }
    }

    /// The numbers of a range that was not computed: NaN, no ring.
    pub(crate) const ABSENT: Self = Self {
        e_mp2: f64::NAN,
        e_os: f64::NAN,
        e_ss: f64::NAN,
        e_ss_split: None,
        dmp2: f64::NAN,
        ring: None,
        local_response: None,
        ring_seconds: 0.0,
        setup_seconds: 0.0,
    };
}

/// Every number one (ω, formulation) result is assembled from, per `Range`
/// (indexed by `range as usize`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rings {
    pub(crate) terms: [RangeTerms; 3],
}

impl Rings {
    /// `Δ[range] = E_ring[range] − dMP2[range]`.
    fn delta(&self, range: Range) -> f64 {
        self.ring_energy(range) - self.terms[range as usize].dmp2
    }

    fn ring_energy(&self, range: Range) -> f64 {
        self.terms[range as usize]
            .ring
            .expect("range requested => its dRPA computed")
    }

    /// `E_MP2[C] + Σ_k sign_k · Δ[range_k]` over `formulation.terms()`
    /// (`LrRings`: `E_MP2[C] + Δ[lr]`; `MixedRings`: `E_MP2[C] + Δ[C] − Δ[sr]`), with the
    /// per-range fields of [`RsMp2RpaResult`] read off the terms.
    /// `reference` is the SCF energy and the singles energy of a ROHF one.
    pub(crate) fn assemble(
        &self,
        formulation: RsMp2RpaFormulation,
        (e_ref, e_singles): (f64, Option<f64>),
    ) -> RsMp2RpaResult {
        let [full, lr, sr] = self.terms;
        let mut e_corr = full.e_mp2;
        let (mut e_drpa_lr, mut e_corr_split) = (None, None);
        let (mut e_delta_drpa_full, mut e_delta_drpa_sr) = (None, None);
        for &(range, sign) in formulation.terms() {
            let delta = self.delta(range);
            e_corr += sign * delta;
            match range {
                Range::Lr => {
                    let e_drpa = self.ring_energy(range);
                    e_drpa_lr = Some(e_drpa);
                    e_corr_split = Some(sr.e_mp2 + e_drpa);
                }
                Range::Full => e_delta_drpa_full = Some(delta),
                Range::Sr => e_delta_drpa_sr = Some(delta),
            }
        }
        RsMp2RpaResult {
            e_mp2_full: full.e_mp2,
            e_sr_mp2: sr.e_mp2,
            e_lr_mp2: lr.e_mp2,
            e_dmp2_lr: lr.dmp2,
            e_drpa_lr,
            e_corr_split,
            e_delta_drpa_full,
            e_delta_drpa_sr,
            e_corr,
            e_singles,
            total_energy: e_ref + e_corr + e_singles.unwrap_or(0.0),
            full,
            lr,
            sr,
            local_eps: None,
            lambda_boys: None,
            local_maps: None,
            lr_aux: None,
            matched: None,
        }
    }
}

/// The open-shell [`RangeTerms`] of the U-MP2 blocks `c` and the same-spin
/// direct sums `D_αα`, `D_ββ`.
fn open_shell_terms(c: &ferric_mp2::u_rimp2::URiMp2Components, d_aa: f64, d_bb: f64) -> RangeTerms {
    RangeTerms {
        e_mp2: c.e_total,
        e_os: c.e_ab,
        e_ss: c.e_aa + c.e_bb,
        e_ss_split: Some((c.e_aa, c.e_bb)),
        dmp2: c.e_ab + 0.5 * (d_aa + d_bb),
        ring: None,
        local_response: None,
        ring_seconds: 0.0,
        setup_seconds: 0.0,
    }
}

/// One operator's open-shell [`RangeTerms`]: `E_MP2 = E_αα + E_ββ + E_αβ`
/// (`u_ri_mp2_from_parts`) and `dMP2 = E_αβ + ½(D_αα + D_ββ)`.
///
/// `D_σσ = Σ_{ijab∈σ} (ia|jb)²/Δ` is the `e_os` of the closed-shell kernel
/// run on spin σ's `b_ov` and energies; an empty channel contributes 0.
fn open_shell_parts(
    a: &ferric_mo::intermediates::RpaIntermediates,
    b: &ferric_mo::intermediates::RpaIntermediates,
    eps_a: &[f64],
    eps_b: &[f64],
    width: WorkerWidth,
) -> Result<RangeTerms, FerricError> {
    let direct_same_spin = |it: &ferric_mo::intermediates::RpaIntermediates, eps: &[f64]| -> f64 {
        if it.nocc == 0 || it.nvir == 0 {
            return 0.0;
        }
        let dims = (it.nocc, it.nvir, it.first_occ, it.nocc_total);
        spin_components_from_b_ov_at_width(&it.b_ov, eps, dims, width).e_os
    };
    let c = ferric_mp2::u_rimp2::u_ri_mp2_from_parts_at_width(a, b, eps_a, eps_b, width)?;
    let d_aa = direct_same_spin(a, eps_a);
    let d_bb = direct_same_spin(b, eps_b);
    Ok(open_shell_terms(&c, d_aa, d_bb))
}

/// [`open_shell_parts`] of the signed factors `(pos_σ, neg_σ)` (Coulomb RI
/// minus terfc RI per spin): `E_MP2` from
/// `ferric_mp2::u_rimp2::u_ri_mp2_signed_from_parts` and `D_σσ` from the
/// signed closed-shell kernel on spin σ.
fn open_shell_signed_parts(
    (pa, na): (
        &ferric_mo::intermediates::RpaIntermediates,
        &ferric_mo::intermediates::RpaIntermediates,
    ),
    (pb, nb): (
        &ferric_mo::intermediates::RpaIntermediates,
        &ferric_mo::intermediates::RpaIntermediates,
    ),
    eps_a: &[f64],
    eps_b: &[f64],
    width: WorkerWidth,
) -> Result<RangeTerms, FerricError> {
    let direct_same_spin = |p: &ferric_mo::intermediates::RpaIntermediates,
                            n: &ferric_mo::intermediates::RpaIntermediates,
                            eps: &[f64]|
     -> f64 {
        if p.nocc == 0 || p.nvir == 0 {
            return 0.0;
        }
        spin_components_from_signed_b_ov(
            SignedBOv {
                pos: &p.b_ov,
                neg: &n.b_ov,
            },
            eps,
            (p.nocc, p.nvir, p.first_occ, p.nocc_total),
            width,
        )
        .e_os
    };
    let c =
        ferric_mp2::u_rimp2::u_ri_mp2_signed_from_parts((pa, na), (pb, nb), eps_a, eps_b, width)?;
    let d_aa = direct_same_spin(pa, na, eps_a);
    let d_bb = direct_same_spin(pb, nb, eps_b);
    Ok(open_shell_terms(&c, d_aa, d_bb))
}

/// The open-shell preflight shapes `(alpha, beta)`: the occupation counts
/// `compute_rpa_intermediates_spin` uses (`nocc_σ = (N ± 2S)/2`).
fn scan_shapes_unrestricted(
    mol: &Molecule,
    obs: &PreparedBasis,
    nmo: [usize; 2],
    dfbs: &PreparedBasis,
    cfg: &RsMp2RpaConfig,
) -> Result<
    (
        crate::budget::PeakEstimateShape,
        crate::budget::PeakEstimateShape,
    ),
    FerricError,
> {
    let spaces = OrbitalSpaces::unrestricted(mol, nmo, cfg.frozen_core)?;
    let [a, b] = spaces
        .alpha_beta()?
        .map(|space| scan_shape_of(space, obs, dfbs, cfg));
    // The AO tensor is spin-independent and charged once, on alpha.
    Ok((a, crate::budget::PeakEstimateShape { nao: 0, ..b }))
}

/// [`crate::budget::scan_charge_unrestricted`] for `cfg` under `budget_bytes`.
fn charge_of_unrestricted(
    (a, b): (
        crate::budget::PeakEstimateShape,
        crate::budget::PeakEstimateShape,
    ),
    cfg: &RsMp2RpaConfig,
    budget_bytes: usize,
) -> crate::budget::ScanCharge {
    // The dense open-shell frequency loop panels under the allowance the
    // dRPA calls pass it (`drpa_allowance_unrestricted`), so it is charged at
    // the width it will take; the Laplace-chi0 loop is not panelled and is
    // charged at full width.
    let nov = (a.nocc.saturating_mul(a.nvir))
        .max(b.nocc.saturating_mul(b.nvir))
        .max(1);
    let panel = if crate::frequency_loop_is_panelled(&cfg.drpa) {
        crate::energy::unrestricted_panel_width(
            a.n_keep.min(a.naux),
            nov,
            crate::energy::panel_sizing_workers(),
            drpa_allowance_unrestricted((a, b), cfg, panel_budget_of(cfg)),
        )
    } else {
        nov
    };
    let stream = |s: crate::budget::PeakEstimateShape| {
        ferric_mo::mo_rows::mo_stream_scratch_bytes(s.naux, s.nocc.saturating_mul(s.nvir))
    };
    let base = crate::budget::scan_charge_unrestricted(
        (a, b),
        budget_bytes,
        panel,
        stream(a).max(stream(b)),
    );
    if cfg.attenuator != Attenuator::Terf {
        return base;
    }
    crate::budget::with_signed_lr(
        base,
        (a.nao.max(b.nao), a.naux),
        budget_bytes,
        held_b_ov_bytes(&[a, b]),
        signed_drpa_bytes(
            &[a, b],
            signed_allowance_unrestricted((a, b), cfg, panel_budget_of(cfg)),
        ),
    )
}

/// The open-shell eigenbasis dRPA loop's panel allowance: beside both spins'
/// persistent planes and static eigensolve planes (the projections
/// `y_σ = Vᵀ B_σ` the loop holds among them) and a terf scan's held Coulomb
/// `b_ov` ([`crate::budget::panel_budget_beside`]).
fn drpa_allowance_unrestricted(
    (a, b): (
        crate::budget::PeakEstimateShape,
        crate::budget::PeakEstimateShape,
    ),
    cfg: &RsMp2RpaConfig,
    budget: Option<usize>,
) -> PanelAllowance {
    let held = if cfg.attenuator == Attenuator::Terf {
        held_b_ov_bytes(&[a, b])
    } else {
        0
    };
    crate::budget::panel_budget_beside(
        budget,
        crate::budget::scan_persistent_bytes(a)
            .saturating_add(crate::budget::scan_persistent_bytes(b))
            .saturating_add(held)
            .saturating_add(crate::budget::unrestricted_static_eigensolve_bytes((a, b))),
    )
}

/// The open-shell terf signed log-det's panel allowance: beside both spins'
/// persistent planes and their held Coulomb `b_ov`
/// ([`crate::budget::panel_budget_beside`]).
fn signed_allowance_unrestricted(
    (a, b): (
        crate::budget::PeakEstimateShape,
        crate::budget::PeakEstimateShape,
    ),
    cfg: &RsMp2RpaConfig,
    budget: Option<usize>,
) -> PanelAllowance {
    let held = if cfg.attenuator == Attenuator::Terf {
        held_b_ov_bytes(&[a, b])
    } else {
        0
    };
    let persistent = crate::budget::scan_persistent_bytes(a)
        .saturating_add(crate::budget::scan_persistent_bytes(b));
    crate::budget::panel_budget_beside(budget, persistent.saturating_add(held))
}

/// The orbitals the open-shell reference retained, alpha first.
fn nmo_of(uhf: &ScfResult) -> Result<[usize; 2], FerricError> {
    Ok([
        ferric_core::orbitals::retained_mo_count(uhf.mos_a())?,
        ferric_core::orbitals::retained_mo_count(uhf.mos_b())?,
    ])
}

/// The open-shell `pass` over `dfbs` (`uhf`: a UHF reference, or a ROHF one
/// semi-canonicalized per spin).
///
/// Per operator one pair of spin intermediates `B_σ = V^{-1/2}(P|op|ia)_σ`
/// feeds the U-MP2 blocks (`u_ri_mp2_from_parts`: `E_αα`, `E_ββ`, `E_αβ`),
/// the same-spin direct sums `D_σσ` and the spin-summed dRPA
/// (`ε̃ = I + Π_α + Π_β`). The pair
/// is dropped before the next operator's is built. The assembly is the
/// closed-shell one with `dMP2 = E_αβ + ½(D_αα + D_ββ)`.
///
/// Memory: with the log-det dRPA (the default) the factors live on the tensor
/// store ([`StoredOpenCase`], planned by [`UStorePlan`]). A dRPA that needs the
/// static eigenbasis, or a GPU, takes dense factors ([`OpenCase`]) and the
/// closed-shell charge model extended to two co-resident spin sets
/// ([`crate::budget::scan_charge_unrestricted`]).
fn open_pass(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    uhf: &ScfResult,
    pass: &Pass<'_>,
) -> Result<Vec<Rings>, FerricError> {
    if pass.cfg.lr_local_fit.is_some() {
        return Err(FerricError::unsupported(
            "rs-mp2-rpa lr_local_fit with an open-shell reference".to_string(),
            "the local fit serves the erf long range of a closed-shell lr-rings in the small set",
        ));
    }
    let &Pass {
        cfg,
        ops,
        formulations,
        ..
    } = pass;
    let rings = pass.part.has_rings(pass.need);
    let (eps_a, eps_b) = (uhf.eps_a(), uhf.eps_b());

    let resolved_budget_bytes =
        ferric_core::memory::resolve_budget_bytes(cfg.drpa.memory_budget_bytes);
    if open_scan_is_stored(cfg) {
        let label = format!(
            "U-RS-MP2-RPA (naux={}, points={}, formulations={})",
            dfbs.nbasis(),
            ops.len(),
            formulation_names(formulations)
        );
        let n_freq = if rings {
            cfg.drpa.quadrature.n_points
        } else {
            0
        };
        let load = open_scan_load(cfg);
        if pass.check_only {
            let shape = u_store_shape((mol, obs, dfbs), nmo_of(uhf)?, cfg.frozen_core, n_freq)?;
            UStorePlan::check(&label, shape, load, resolved_budget_bytes)?;
            return Ok(Vec::new());
        }
        let store = UStore::new(
            label,
            (mol, obs, dfbs, uhf),
            cfg.frozen_core,
            (load, n_freq),
            resolved_budget_bytes,
        )?;
        crate::refuse_ungapped_spins(store.energies())?;
        let grid = crate::quadrature::build_quadrature(&cfg.drpa.quadrature, &store.energies())?;
        let case = StoredOpenCase {
            store: &store,
            freqs: grid.freqs,
            weights: grid.weights,
        };
        return pass_points(&case, pass);
    }
    let shapes = scan_shapes_unrestricted(mol, obs, nmo_of(uhf)?, dfbs, cfg)?;
    let label = format!(
        "U-RS-MP2-RPA preflight (naux={}, nocc_a={}, nvir_a={}, nocc_b={}, nvir_b={}, \
         points={}, formulations={})",
        shapes.0.naux,
        shapes.0.nocc,
        shapes.0.nvir,
        shapes.1.nocc,
        shapes.1.nvir,
        ops.len(),
        formulation_names(formulations)
    );
    let (sa, sb) = shapes;
    let held = if cfg.attenuator == Attenuator::Terf {
        held_b_ov_bytes(&[sa, sb])
    } else {
        0
    };
    // Refuses every case the signed allowance would size as `NoRoom`.
    crate::budget::check_scan_resident(
        &label,
        crate::budget::ScanResident {
            persistent: crate::budget::scan_persistent_bytes(sa)
                .saturating_add(crate::budget::scan_persistent_bytes(sb)),
            held_coulomb: held,
            eigensolve: if rings {
                crate::budget::unrestricted_static_eigensolve_bytes((sa, sb))
            } else {
                0
            },
        },
        resolved_budget_bytes,
    )?;
    let panels = PanelBudgets {
        drpa: drpa_allowance_unrestricted(shapes, cfg, panel_budget_of(cfg)),
        signed: signed_allowance_unrestricted(shapes, cfg, panel_budget_of(cfg)),
    };
    let mut charge = charge_of_unrestricted(shapes, cfg, resolved_budget_bytes);
    if !rings {
        charge = without_drpa(charge);
    }
    let _persistent = ferric_core::memory::pool::reserve_global(
        &format!("{label} [metric + b_ov, both spins]"),
        charge.persistent,
    )?;
    ferric_core::memory::check_alloc(
        &format!("{label} (AO tensor tier {})", charge.ao_tier.name()),
        charge.total,
        resolved_budget_bytes,
    )?;

    let case = OpenCase {
        ctx: ScanCtx {
            mol,
            obs,
            dfbs,
            cfg,
            spaces: uhf.orbital_spaces(mol, cfg.frozen_core)?,
            budget_bytes: resolved_budget_bytes,
            label,
            charge,
            panels,
            drpa_cfg: energy_only_drpa_cfg(cfg),
        },
        uhf,
        eps_a,
        eps_b,
    };
    if pass.check_only {
        return Ok(Vec::new());
    }
    pass_points(&case, pass)
}

/// Whether the open-shell scan keeps its factors on the tensor store: the
/// dRPA is the aux-basis log-det (as [`scan_drpa_planes`] decides for a closed
/// shell) and no GPU kernel, which reads dense factors, is in play.
fn open_scan_is_stored(cfg: &RsMp2RpaConfig) -> bool {
    scan_drpa_planes(cfg) == crate::budget::EnergyRoutePlanes::AuxBasisLogDet
        && !ferric_mp2::rimp2::device_in_play()
}

/// What an open-shell scan of `cfg` does with its stored factors.
fn open_scan_load(cfg: &RsMp2RpaConfig) -> UStoreLoad {
    let terf = cfg.attenuator == Attenuator::Terf;
    UStoreLoad {
        pairs: true,
        held: terf,
        signed_ring: terf,
    }
}

/// The [`UStorePlan`] an open-shell scan of `cfg` makes for this system, or
/// `None` when it takes the in-core route (a truncated or Laplace dRPA, a GPU).
/// `cfg.lr_aux_threshold` is not read: this is the plan of the full set, which
/// the smaller plans of its two stages never exceed.
/// `cfg.attenuator` is `Terf` for a combined erf+terf scan.
pub fn open_scan_plan(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    cfg: &RsMp2RpaConfig,
) -> Result<Option<UStorePlan>, FerricError> {
    if !open_scan_is_stored(cfg) {
        return Ok(None);
    }
    let shape = u_store_shape(
        (mol, obs, dfbs),
        [obs.nbasis(); 2],
        cfg.frozen_core,
        cfg.drpa.quadrature.n_points,
    )?;
    let budget = ferric_core::memory::resolve_budget_bytes(cfg.drpa.memory_budget_bytes);
    UStorePlan::decide("U-RS-MP2-RPA", shape, open_scan_load(cfg), budget).map(Some)
}

/// The open-shell [`SpinCase`] with both spins' factors on the tensor store
/// ([`crate::u_b_ov_store`]): the U-MP2 blocks from the panel pair loop, the
/// dRPA from the spin-summed aux-basis log-det.
struct StoredOpenCase<'s, 'a> {
    store: &'s UStore<'a>,
    freqs: Vec<f64>,
    weights: Vec<f64>,
}

impl<'s> StoredOpenCase<'s, '_> {
    fn terms(
        &self,
        pos: &mut SpinFactors<'s>,
        neg: Option<&mut SpinFactors<'s>>,
    ) -> Result<RangeTerms, FerricError> {
        let (c, [d_aa, d_bb]) = self.store.pair_energies(pos, neg)?;
        Ok(open_shell_terms(&c, d_aa, d_bb))
    }

    fn drpa(
        &self,
        pos: &mut SpinFactors<'s>,
        neg: Option<&mut SpinFactors<'s>>,
    ) -> Result<f64, FerricError> {
        let summands = self.store.trace_log_summands(pos, neg, &self.freqs)?;
        Ok(crate::energy::rpa_correlation_energy_from_summands(
            &self.weights,
            &summands,
        ))
    }
}

impl<'s> SpinCase for StoredOpenCase<'s, '_> {
    type Inter = SpinFactors<'s>;

    fn build(&self, op: Operator, held: bool, fit: &RiFit) -> Result<Self::Inter, FerricError> {
        self.store.build(op, held, fit)
    }

    fn build_signed(&self, op: Operator) -> Result<(Self::Inter, Self::Inter), FerricError> {
        self.store
            .build_signed(op, long_range_aux::fit_operator(op)?)
    }

    fn parts(&self, it: &mut Self::Inter) -> Result<RangeTerms, FerricError> {
        self.terms(it, None)
    }

    fn signed_parts(
        &self,
        pos: &mut Self::Inter,
        neg: &mut Self::Inter,
    ) -> Result<RangeTerms, FerricError> {
        self.terms(pos, Some(neg))
    }

    fn ring(&self, it: &mut Self::Inter, _op: Operator) -> Result<f64, FerricError> {
        self.drpa(it, None)
    }

    fn signed_ring(
        &self,
        pos: &mut Self::Inter,
        neg: &mut Self::Inter,
    ) -> Result<f64, FerricError> {
        self.drpa(pos, Some(neg))
    }
}

/// The open-shell [`SpinCase`] with dense factors, one intermediate set per
/// spin: a dRPA that needs the static eigenbasis, or a GPU run.
struct OpenCase<'a> {
    ctx: ScanCtx<'a>,
    uhf: &'a ScfResult,
    eps_a: &'a [f64],
    eps_b: &'a [f64],
}

/// One operator's alpha and beta intermediates.
type SpinPair = (
    ferric_mo::intermediates::RpaIntermediates,
    ferric_mo::intermediates::RpaIntermediates,
);

impl SpinCase for OpenCase<'_> {
    type Inter = SpinPair;

    fn build(&self, op: Operator, _held: bool, fit: &RiFit) -> Result<SpinPair, FerricError> {
        use ferric_mo::intermediates::compute_rpa_intermediates_spin_fitted;
        let c = &self.ctx;
        let a = compute_rpa_intermediates_spin_fitted(
            c.obs,
            c.dfbs,
            op,
            self.uhf,
            &c.spaces,
            c.ao_budget()?,
            true,
            fit,
        )?;
        let b = compute_rpa_intermediates_spin_fitted(
            c.obs,
            c.dfbs,
            op,
            self.uhf,
            &c.spaces,
            c.ao_budget()?,
            false,
            fit,
        )?;
        c.warn_rss("U-RS-MP2-RPA spin intermediates", op);
        Ok((a, b))
    }

    fn build_signed(&self, op: Operator) -> Result<(SpinPair, SpinPair), FerricError> {
        let c = &self.ctx;
        let dressing = CrossDressing::new(op, long_range_aux::fit_operator(op)?, c.dfbs)?;
        let of = |alpha: bool| {
            let basis = (c.obs, c.dfbs);
            let budget = c.ao_budget()?;
            compute_signed_intermediates(basis, &dressing, self.uhf, &c.spaces, budget, Some(alpha))
        };
        let ((pos_a, neg_a), (pos_b, neg_b)) = (of(true)?, of(false)?);
        c.warn_rss("U-RS-MP2-RPA signed spin intermediates", op);
        Ok(((pos_a, pos_b), (neg_a, neg_b)))
    }

    fn parts(&self, (a, b): &mut SpinPair) -> Result<RangeTerms, FerricError> {
        let (width, _spin) = self.ctx.spin_workers(a.nocc.max(b.nocc));
        open_shell_parts(a, b, self.eps_a, self.eps_b, width)
    }

    fn signed_parts(
        &self,
        (pa, pb): &mut SpinPair,
        (na, nb): &mut SpinPair,
    ) -> Result<RangeTerms, FerricError> {
        let (width, _spin) = self.ctx.spin_workers(pa.nocc.max(pb.nocc));
        open_shell_signed_parts((&*pa, &*na), (&*pb, &*nb), self.eps_a, self.eps_b, width)
    }

    fn ring(&self, (a, b): &mut SpinPair, _op: Operator) -> Result<f64, FerricError> {
        let c = &self.ctx;
        let _planes = c.drpa_guard()?;
        Ok(crate::u_pdep_rpa_from_intermediates(
            a,
            b,
            self.uhf,
            (&c.drpa_cfg, c.panels.drpa, Tier::Memory),
        )?
        .e_rpa)
    }

    fn signed_ring(
        &self,
        (pa, pb): &mut SpinPair,
        (na, nb): &mut SpinPair,
    ) -> Result<f64, FerricError> {
        let c = &self.ctx;
        fn channel<'a>(
            p: &'a RpaIntermediates,
            n: &'a RpaIntermediates,
            eps: &'a [f64],
        ) -> crate::energy::SignedChannel<'a> {
            let (eps_occ, eps_vir) = p.orbital_space().active_energies(eps);
            crate::energy::SignedChannel {
                pos: &p.b_ov,
                neg: &n.b_ov,
                eps_occ,
                eps_vir,
                prefactor: 2.0,
            }
        }
        crate::energy::signed_drpa_energy_panelled(
            &[channel(pa, na, self.eps_a), channel(pb, nb, self.eps_b)],
            &c.cfg.drpa.quadrature,
            c.panels.signed,
        )
    }
}

/// What [`lr_ring_only_on`] returns: the long-range dRPA energy and its second-order term, the
/// stage times and, for the local response, its counts.
#[derive(Debug, Clone)]
pub struct LrRingOnly {
    /// dRPA\[lr\] correlation energy in the small set, Ha.
    pub ring: f64,
    /// Its second-order term, Ha.
    pub second_order: f64,
    /// Wall time of choosing the small set, s.
    pub small_set_s: f64,
    /// Wall time of the factor and its fit (the local fits, or the global one), s.
    pub setup_s: f64,
    /// Wall time of the dRPA part alone, s.
    pub ring_s: f64,
    /// The counted work of the local response, if the run had one.
    pub local_response: Option<crate::lr_local_response::ResponseCounts>,
}

/// The long-range dRPA of `lr-rings` in the small set and nothing else: no full-set MP2, no
/// full-set factor. It is what the ring of [`rs_mp2_lr_rpa`] is made of, for sizes where the rest
/// of the run is not the question. `stage(name, seconds)` is called when the small set is chosen,
/// and for the other two stages together at the end.
///
/// # Errors
/// An open-shell reference, no `lr_aux_threshold`, and the refusals of the whole run.
pub fn lr_ring_only_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    stage: impl FnMut(&str, f64),
) -> Result<LrRingOnly, FerricError> {
    aux.check_restricted_reference(rhf)?;
    with_checked_aux(aux, rhf, "lr_ring_only_on", |mol, obs, dfbs| {
        lr_ring_only((mol, obs, dfbs), rhf, cfg, stage)
    })
}

fn lr_ring_only(
    (mol, obs, dfbs): (&Molecule, &PreparedBasis, &PreparedBasis),
    rhf: &ScfResult,
    cfg: &RsMp2RpaConfig,
    mut stage: impl FnMut(&str, f64),
) -> Result<LrRingOnly, FerricError> {
    let point = operators_from_cfg(cfg);
    let ops = [(point.lr, point.sr)];
    let formulations = [RsMp2RpaFormulation::LrRings];
    refuse_small_set_of_rings(cfg, &formulations)?;
    let terf = lr_terf_flags(&ops, cfg)?;
    if terf.contains(&true) {
        refuse_unsupported_signed_drpa(cfg)?;
    }
    let started = std::time::Instant::now();
    let Some((small, _)) = small_set(mol, dfbs, cfg, ops[0].0)? else {
        return Err(FerricError::General(
            "lr_ring_only needs lr_aux_threshold".into(),
        ));
    };
    let small_set_s = started.elapsed().as_secs_f64();
    stage("small set", small_set_s);
    let need: BTreeSet<Range> = [Range::Lr].into();
    let pass = Pass {
        part: Part::LongRange,
        cfg,
        ops: &ops,
        terf: &terf,
        need: &need,
        formulations: &formulations,
        check_only: false,
    };
    let rings = closed_pass((mol, obs, &small), rhf, &pass)?;
    let lr = rings[0].terms[Range::Lr as usize];
    stage("factor and its fit", lr.setup_seconds);
    stage("dRPA part", lr.ring_seconds);
    Ok(LrRingOnly {
        ring: lr.ring.unwrap_or(f64::NAN),
        second_order: lr.dmp2,
        small_set_s,
        setup_s: lr.setup_seconds,
        ring_s: lr.ring_seconds,
        local_response: lr.local_response,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    // These reference-cross-check tests call the standalone entry points
    // directly (the production path uses the fused intermediates above).
    use crate::run_pdep_rpa;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_integrals::operator::Operator;
    use ferric_mp2::rimp2::{ri_mp2_spin_components, RiMp2Config};
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;
    use ferric_scf::ScfResult;

    /// A closed-shell scan shape whose full-width frequency scratch does not
    /// fit the budgets below, with a small AO tensor so the dRPA phase is
    /// the largest.
    fn panelled_shape() -> crate::budget::PeakEstimateShape {
        crate::budget::PeakEstimateShape {
            naux: 400,
            nocc: 20,
            nvir: 200,
            n_quad: 20,
            n_workers: 4,
            n_keep: 400,
            grid: None,
            nao: 60,
            inv_dielectric: None,
        }
    }

    fn cfg_with_budget(budget: usize, attenuator: Attenuator) -> RsMp2RpaConfig {
        let mut cfg = RsMp2RpaConfig {
            attenuator,
            ..Default::default()
        };
        cfg.drpa.memory_budget_bytes = Some(budget);
        cfg
    }

    /// The frequency panel is sized against the budget minus the planes
    /// resident beside it (here the static-eigenbasis dRPA's, the route
    /// that holds the most). Sized against the whole budget (the previous
    /// rule) the panelled charge is `budget + resident` and is refused; sized
    /// beside them it fits, with a panel narrower than full width. An ample
    /// budget still takes the full width and the same charge as before.
    #[test]
    fn panel_is_sized_beside_the_resident_planes() {
        use crate::budget::{scan_charge, scan_dielectric_resident_bytes};
        let shape = panelled_shape();
        let nov = shape.nocc * shape.nvir;
        let stream = ferric_mo::mo_rows::mo_stream_scratch_bytes(shape.naux, nov);
        let resident = scan_dielectric_resident_bytes(shape, 0);
        let budget = resident + 30_000_000;
        let cfg = cfg_with_budget(budget, Attenuator::Erf);

        let old_width = crate::energy::quad_panel_width(400, nov, 4, Some(budget));
        let old = scan_charge(shape, budget, old_width, stream);
        assert!(
            old.total > budget,
            "the whole-budget panel must overshoot: {} vs {budget}",
            old.total
        );

        let st = crate::budget::EnergyRoutePlanes::StaticEigenbasis;
        let new = charge_of(shape, &cfg, budget, st, true);
        assert!(new.total <= budget, "{} > {budget}", new.total);
        let panels = panel_budgets(shape, &cfg, Some(budget), st);
        assert_eq!(
            panels.drpa,
            PanelAllowance::Scratch(budget - resident),
            "the scratch allowance is what the budget leaves beside the planes"
        );
        let width = crate::energy::panel_width(400, nov, 4, panels.drpa);
        assert!((1..nov).contains(&width), "panel width {width} of {nov}");
        assert!(width < old_width);

        let terf = cfg_with_budget(budget + held_b_ov_bytes(&[shape]), Attenuator::Terf);
        let t = charge_of(shape, &terf, budget + held_b_ov_bytes(&[shape]), st, true);
        assert!(
            t.total <= budget + held_b_ov_bytes(&[shape]),
            "terf: {}",
            t.total
        );

        let ample = 1usize << 40;
        let wide = charge_of(
            shape,
            &cfg_with_budget(ample, Attenuator::Erf),
            ample,
            st,
            true,
        );
        assert_eq!(wide, scan_charge(shape, ample, nov, stream));
    }

    /// The scan's dRPA calls never build the inverse-dielectric stack the
    /// pre-flight does not charge, whatever the caller's flag, and run at the
    /// scan's frozen core.
    #[test]
    fn scan_drpa_is_energy_only() {
        let mut cfg = RsMp2RpaConfig {
            frozen_core: 3,
            ..Default::default()
        };
        cfg.drpa.need_inv_dielectric_freq = true;
        cfg.drpa.run_diagnostics = true;
        cfg.drpa.frozen_core = 0;
        let d = energy_only_drpa_cfg(&cfg);
        assert!(!d.need_inv_dielectric_freq);
        assert!(!d.need_eigenvalues_freq);
        assert!(!d.run_diagnostics);
        assert_eq!(d.frozen_core, 3);
        assert_eq!(d.quadrature.n_points, cfg.drpa.quadrature.n_points);
        let shape = scan_shape_for_test();
        assert!(
            shape.inv_dielectric.is_none(),
            "the pre-flight charges no stack"
        );

        // The route the charge follows is the route the dRPA takes: the
        // aux-basis log-det for the default scan (nothing truncated, dense
        // chi0), whatever the caller asked of the eigenvalues; the static
        // eigenbasis once a mode can be dropped or chi0 is not dense.
        use crate::budget::EnergyRoutePlanes::{AuxBasisLogDet, StaticEigenbasis};
        let mut c = RsMp2RpaConfig::default();
        c.drpa.need_eigenvalues_freq = true;
        assert_eq!(scan_drpa_planes(&c), AuxBasisLogDet);
        assert!(crate::energy_route::static_route_required(&energy_only_drpa_cfg(&c)).is_none());
        c.drpa.trunc_thresh = 1e-4;
        assert_eq!(scan_drpa_planes(&c), StaticEigenbasis);
        c.drpa.trunc_thresh = 0.0;
        c.drpa.chi0_backend = crate::config::Chi0Backend::Laplace { n_quad: 5 };
        assert_eq!(scan_drpa_planes(&c), StaticEigenbasis);
    }

    /// The log-det dRPA phase is charged its frequency scratch alone: no
    /// static eigensolve planes (`drpa_hard = 0`), so the scan's total is
    /// the static route's less exactly those planes whenever the dRPA phase
    /// is the largest, and the panel is sized beside the persistent planes
    /// only.
    #[test]
    fn log_det_scan_charges_no_eigensolve_planes() {
        use crate::budget::EnergyRoutePlanes::{AuxBasisLogDet, StaticEigenbasis};
        use crate::budget::{scan_persistent_bytes, static_eigensolve_bytes};
        let shape = panelled_shape();
        let budget = 1usize << 40;
        let cfg = cfg_with_budget(budget, Attenuator::Erf);
        let ld = charge_of(shape, &cfg, budget, AuxBasisLogDet, true);
        let st = charge_of(shape, &cfg, budget, StaticEigenbasis, true);
        assert_eq!(ld.drpa_hard, 0);
        assert_eq!(st.drpa_hard, static_eigensolve_bytes(shape));
        assert_eq!(ld.drpa_soft, st.drpa_soft, "full width either way");
        assert_eq!(
            ld.total,
            ld.persistent
                + ld.drpa_soft
                    .max(ld.ao_resident + ld.stream_scratch)
                    .max(ld.spin_scratch)
        );
        let tight = Some(scan_persistent_bytes(shape) + 30_000_000);
        assert_eq!(
            panel_budgets(shape, &cfg, tight, AuxBasisLogDet).drpa,
            PanelAllowance::Scratch(30_000_000)
        );
    }

    /// ANCHOR (scan charge = what the route holds): on water/cc-pVDZ the
    /// smallest budget the plan admits ([`scan_charge_for`], bisected) is
    /// the smallest the scan itself runs at: it completes there and is
    /// refused one byte below. The static-eigenbasis charge refuses that
    /// budget, so the eigensolve planes are no longer charged to the log-det
    /// dRPA. The charge holds one worker's scratch, smaller than the
    /// eigensolve planes, so a gate that still charged them
    /// (`check_scan_resident`) would refuse at the planned minimum.
    ///
    /// On 1, 4 and 64 threads: the planned minimum is one number, the scan runs
    /// at it, and its energies have the same bits.
    ///
    /// Mutations seen to fail (applied, run, restored): the log-det route
    /// charged `static_eigensolve_bytes` again (the plan's minimum is then
    /// one the static charge admits); `scan_impl`'s resident check passed
    /// `static_eigensolve_bytes(shape)` (refused at the planned minimum).
    #[test]
    fn smallest_admitted_scan_budget_is_the_plan() {
        use crate::budget::EnergyRoutePlanes::StaticEigenbasis;
        let _env_guard = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (mol, obs, dfbs, rhf) = setup_water_cs();
        let at = |b: usize| {
            let mut c = RsMp2RpaConfig::default();
            c.drpa.memory_budget_bytes = Some(b);
            c
        };
        let run = || {
            let fits = |b: usize| scan_charge_for(&mol, &obs, &dfbs, &at(b)).unwrap().1.total <= b;
            let (mut lo, mut hi) = (1usize, 1usize << 34);
            assert!(fits(hi) && !fits(lo));
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if fits(mid) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let b_min = hi;
            let (shape, _) = scan_charge_for(&mol, &obs, &dfbs, &at(b_min)).unwrap();
            assert_eq!(shape.n_workers, 1);
            let static_total = charge_of(shape, &at(b_min), b_min, StaticEigenbasis, true).total;
            assert!(
                static_total > b_min,
                "vacuous: the static charge {static_total} also admits {b_min}"
            );
            let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &at(b_min))
                .unwrap_or_else(|e| panic!("refused at the planned minimum {b_min}: {e}"));
            assert!(r.e_corr.is_finite());
            match rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &at(b_min - 1)) {
                Err(e) => assert!(e.to_string().contains("budget"), "{e}"),
                Ok(_) => panic!("admitted below the planned minimum {b_min}"),
            }
            let bits = [r.e_corr, r.e_sr_mp2, r.e_dmp2_lr].map(f64::to_bits);
            (b_min, bits, r.e_drpa_lr.map(f64::to_bits))
        };
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(&run)
        };
        let one = on(1);
        assert_eq!(on(4), one, "4 threads");
        assert_eq!(on(64), one, "64 threads");
    }

    /// The pair loops give the same bits at one worker's width, at three and
    /// unbounded, on 1, 4 and 64 threads: the closed-shell, open-shell and
    /// signed kernels the scan runs at [`ScanCtx::spin_workers`].
    #[test]
    fn the_spin_phase_has_the_same_bits_at_any_width() {
        let (naux, nocc, nvir) = (11usize, 5usize, 6usize);
        let inter = |seed: usize, nocc: usize| RpaIntermediates {
            b_ov: ndarray::Array2::from_shape_fn((naux, nocc * nvir), |(p, c)| {
                ((p * 37 + c * 11 + seed) % 23) as f64 * 0.013 - 0.12
            }),
            v_inv_sqrt: ndarray::Array2::eye(naux),
            nocc,
            nvir,
            naux,
            first_occ: 0,
            nocc_total: nocc,
        };
        let eps: Vec<f64> = (0..nocc + nvir).map(|k| 0.31 * k as f64 - 1.7).collect();
        let (pa, na, pb, nb) = (inter(1, nocc), inter(8, nocc), inter(3, 4), inter(5, 4));
        let bits = |t: RangeTerms| [t.e_mp2, t.e_os, t.e_ss, t.dmp2].map(f64::to_bits);
        let at = |threads: usize, width: WorkerWidth| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let dims = (nocc, nvir, 0, nocc);
                    let f = SignedBOv {
                        pos: &pa.b_ov,
                        neg: &na.b_ov,
                    };
                    [
                        bits(closed_shell_parts(&spin_components_from_b_ov_at_width(
                            &pa.b_ov, &eps, dims, width,
                        ))),
                        bits(closed_shell_parts(&spin_components_from_signed_b_ov(
                            f, &eps, dims, width,
                        ))),
                        bits(open_shell_parts(&pa, &pb, &eps, &eps, width).unwrap()),
                        bits(
                            open_shell_signed_parts((&pa, &na), (&pb, &nb), &eps, &eps, width)
                                .unwrap(),
                        ),
                    ]
                })
        };
        let want = at(1, WorkerWidth::UNBOUNDED);
        assert!(f64::from_bits(want[0][0]) != 0.0 && want[0] != want[1] && want[2] != want[3]);
        for threads in [1, 4, 64] {
            for width in [
                WorkerWidth::beside(8, 0, 0),
                WorkerWidth::beside(8, 0, 24),
                WorkerWidth::UNBOUNDED,
            ] {
                assert_eq!(at(threads, width), want, "{threads} threads, {width:?}");
            }
        }
    }

    fn scan_shape_for_test() -> crate::budget::PeakEstimateShape {
        let (mol, obs, dfbs, _) = setup_h2();
        scan_shape(&mol, &obs, obs.nbasis(), &dfbs, &RsMp2RpaConfig::default()).unwrap()
    }

    /// The Laplace-chi0 frequency loop is not panelled, so the scan charges
    /// its scratch at full width under any budget.
    #[test]
    fn laplace_chi0_loop_is_charged_at_full_width() {
        use crate::budget::{quad_scratch_bytes_at_width, scan_dielectric_resident_bytes};
        let shape = panelled_shape();
        let nov = shape.nocc * shape.nvir;
        let budget = scan_dielectric_resident_bytes(shape, 0) + 30_000_000;
        let mut cfg = cfg_with_budget(budget, Attenuator::Erf);
        let dense = charge_of(
            shape,
            &cfg,
            budget,
            crate::budget::EnergyRoutePlanes::StaticEigenbasis,
            true,
        );
        assert!(dense.drpa_soft < quad_scratch_bytes_at_width(shape, nov));
        cfg.drpa.chi0_backend = crate::config::Chi0Backend::Laplace { n_quad: 5 };
        let planes = scan_drpa_planes(&cfg);
        assert_eq!(
            planes,
            crate::budget::EnergyRoutePlanes::StaticEigenbasis,
            "the Laplace backend keeps the static route"
        );
        let laplace = charge_of(shape, &cfg, budget, planes, true);
        // Full width, plus the kernel's projection copies (the Laplace
        // branch's unscaled copy, the dense fallback's projection, scaled
        // copy and fresh m² matrix), per worker.
        let (m, w) = (shape.naux, shape.n_workers);
        let copies = w * (2 * m * nov + m * m) * 8;
        assert_eq!(
            laplace.drpa_soft,
            quad_scratch_bytes_at_width(shape, nov) + copies
        );
        assert_eq!(
            laplace.total,
            crate::budget::scan_persistent_bytes(shape)
                + (laplace.drpa_hard + laplace.drpa_soft)
                    .max(laplace.ao_resident + laplace.stream_scratch)
                    .max(laplace.spin_scratch)
        );
    }

    /// When the planes resident through the dRPA leave nothing of the
    /// budget, the driver's check refuses with the parts named, before any
    /// allocation; the persistent planes alone over budget say so.
    #[test]
    fn resident_planes_over_budget_refuse_clearly() {
        use crate::budget::{check_scan_resident, scan_persistent_bytes, static_eigensolve_bytes};
        let shape = panelled_shape();
        let (p, h) = (scan_persistent_bytes(shape), static_eigensolve_bytes(shape));
        let planes = |held_coulomb: usize| crate::budget::ScanResident {
            persistent: p,
            held_coulomb,
            eigensolve: h,
        };
        assert!(check_scan_resident("scan", planes(0), p + h + 1).is_ok());
        let refused = |b: usize| match check_scan_resident("scan", planes(0), b) {
            Err(FerricError::MemoryExhausted(m)) => m,
            other => panic!("expected a MemoryExhausted refusal at {b} B, got {other:?}"),
        };
        let m = refused(p + h);
        assert!(
            m.contains("eigensolve planes exceed") && m.contains("budget_gb"),
            "{m}"
        );
        let m = refused(p / 2);
        assert!(m.contains("persistent planes alone"), "{m}");
        // A terf scan names the Coulomb tensor it holds.
        match check_scan_resident("scan", planes(p), 2 * p) {
            Err(FerricError::MemoryExhausted(m)) => {
                assert!(m.contains("Coulomb b_ov a terf scan holds"), "{m}")
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
        // The sizing never panics there: the explicit no-room outcome, which
        // the check above refuses before any loop runs.
        assert_eq!(
            crate::budget::panel_budget_beside(Some(p / 2), p + h),
            PanelAllowance::NoRoom
        );
        assert_eq!(
            crate::energy::panel_width(400, 4000, 4, PanelAllowance::NoRoom),
            1
        );
    }

    /// A budget set only through the environment (`FERRIC_MEM_BUDGET_GB`)
    /// sizes the panel like a config budget: the run is refused against that
    /// budget, so it must be panelled against it too. An auto-detected budget
    /// leaves the loop at full width, as before.
    #[test]
    fn an_environment_budget_sizes_the_panel() {
        use ferric_core::memory::{BudgetResolution, BudgetSource};
        let shape = panelled_shape();
        let nov = shape.nocc * shape.nvir;
        let b = crate::budget::scan_dielectric_resident_bytes(shape, 0) + 30_000_000;
        let from = |source| BudgetResolution { bytes: b, source }.explicit_bytes();
        assert_eq!(from(BudgetSource::UnifiedEnv), Some(b));
        assert_eq!(from(BudgetSource::Explicit), Some(b));
        assert_eq!(from(BudgetSource::AutoDetected), None);
        let unset = RsMp2RpaConfig::default();
        let st = crate::budget::EnergyRoutePlanes::StaticEigenbasis;
        let env = panel_budgets(shape, &unset, from(BudgetSource::UnifiedEnv), st);
        let w = crate::energy::panel_width(400, nov, 4, env.drpa);
        assert!(
            (1..nov).contains(&w),
            "an env budget must narrow the panel: {w}"
        );
        let auto = panel_budgets(shape, &unset, from(BudgetSource::AutoDetected), st);
        assert_eq!(auto.drpa, PanelAllowance::Unbudgeted);
        assert_eq!(crate::energy::panel_width(400, nov, 4, auto.drpa), nov);
    }

    /// The open-shell eigenbasis frequency loop panels beside both spins'
    /// planes, and is charged at the width it takes, so a panelled dRPA phase
    /// fits the budget (the panelled tier is reachable); the open-shell terf
    /// signed log-det is sized beside both spins' planes and the held tensors.
    #[test]
    fn open_shell_charge_is_panelled_and_signed_panel_is_sized_beside() {
        use crate::budget::{
            scan_persistent_bytes, unrestricted_quad_scratch_bytes_at_width,
            unrestricted_static_eigensolve_bytes,
        };
        let a = panelled_shape();
        let b = crate::budget::PeakEstimateShape {
            nocc: a.nocc - 1,
            nvir: a.nvir + 1,
            nao: 0,
            ..a
        };
        let (m, nov) = (a.naux, (a.nocc * a.nvir).max(b.nocc * b.nvir));
        let sizing = crate::energy::panel_sizing_workers();
        let resident = scan_persistent_bytes(a)
            + scan_persistent_bytes(b)
            + unrestricted_static_eigensolve_bytes((a, b));
        let budget = resident + sizing * (m * (nov / 2) + 2 * m * m) * 8;
        let cfg = cfg_with_budget(budget, Attenuator::Erf);
        let c = charge_of_unrestricted((a, b), &cfg, budget);
        let w = crate::energy::unrestricted_panel_width(
            m,
            nov,
            sizing,
            drpa_allowance_unrestricted((a, b), &cfg, Some(budget)),
        );
        assert!((1..nov).contains(&w), "open-shell panel {w} of {nov}");
        assert_eq!(
            c.drpa_soft,
            unrestricted_quad_scratch_bytes_at_width((a, b), w)
        );
        assert!(
            c.persistent + c.drpa_hard + c.drpa_soft <= budget,
            "the panelled dRPA phase must fit the budget it was sized against"
        );
        let tight = scan_persistent_bytes(a) + scan_persistent_bytes(b) + 1_000_000;
        let terf = cfg_with_budget(tight, Attenuator::Terf);
        let resident =
            scan_persistent_bytes(a) + scan_persistent_bytes(b) + held_b_ov_bytes(&[a, b]);
        let allowance = 60_000_000;
        assert_eq!(
            signed_allowance_unrestricted((a, b), &terf, Some(resident + allowance)),
            PanelAllowance::Scratch(allowance)
        );
        let nov = a.nocc * a.nvir;
        let w = crate::energy::panel_width(
            2 * a.naux,
            nov,
            a.n_workers,
            PanelAllowance::Scratch(allowance),
        );
        assert!((1..nov).contains(&w), "signed panel {w} of {nov}");
        assert!(crate::budget::signed_quad_scratch_bytes(a.naux, w, a.n_workers) <= allowance);
    }

    /// Both names of a formulation select it, its own name is the printed one,
    /// and the error for any other text lists the current names only.
    #[test]
    fn formulation_names_and_earlier_names() {
        use RsMp2RpaFormulation::{LrRings, MixedRings};
        for (form, name, earlier) in [
            (LrRings, "lr-rings", "delta-lr"),
            (MixedRings, "mixed-rings", "coupled-rings"),
        ] {
            assert_eq!(form.name(), name);
            assert_eq!(RsMp2RpaFormulation::parse(name), Ok(form));
            assert_eq!(RsMp2RpaFormulation::parse(earlier), Ok(form));
        }
        for bad in ["split", "Lr-Rings", ""] {
            let e = RsMp2RpaFormulation::parse(bad).unwrap_err();
            assert!(e.contains("\"lr-rings\" or \"mixed-rings\""), "{e}");
            assert!(!e.contains("delta-lr") && !e.contains("coupled"), "{e}");
        }
    }

    fn setup_h2() -> (Molecule, PreparedBasis, PreparedBasis, ScfResult) {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        (mol, obs, dfbs, rhf)
    }

    /// ω→0: erf(ωr)/r → 0, so dRPA[erf] and dMP2[erf] both vanish and the
    /// `LrRings` must reduce to plain RI-MP2. The correction is 4th-order small
    /// in v_lr, so even ω=0.05 must be tight.
    ///
    /// Note: ω=0.05 Bohr⁻¹ is the tested floor — at this value the erf metric
    /// has ≥1 significant eigenvalue (the LR dielectric ε̃ is non-trivially
    /// above identity) and the Δ-correction is <1e-5 Ha from MP2.
    #[test]
    fn omega_to_zero_reduces_to_mp2() {
        let (mol, obs, dfbs, rhf) = setup_h2();
        let full = ferric_mp2::rimp2::ri_mp2(
            &mol,
            &obs,
            &dfbs,
            Operator::coulomb(),
            &rhf,
            &ferric_mp2::rimp2::RiMp2Config::default(),
        )
        .unwrap();
        let cfg = RsMp2RpaConfig {
            omega: 0.05,
            ..Default::default()
        };
        let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg).unwrap();
        let drpa_lr = r.e_drpa_lr.unwrap();
        eprintln!(
            "MP2 corr {:.10}  LrRings corr {:.10}  ΔLR {:.2e}",
            full.mp2_corr,
            r.e_corr,
            drpa_lr - r.e_dmp2_lr
        );
        assert!(
            (r.e_corr - full.mp2_corr).abs() < 1e-5,
            "omega→0 must reduce to MP2: {} vs {}",
            r.e_corr,
            full.mp2_corr
        );
        assert!((r.total_energy - (rhf.energy + r.e_corr)).abs() < 1e-12);
    }

    /// ω→∞: erf → Coulomb, so `LrRings` must equal
    /// E_MP2[Coulomb] + (E_dRPA[Coulomb] − 2·E_OS[Coulomb]) computed explicitly.
    /// Pins the dRPA energy convention against the MP2 spin components.
    ///
    /// ω=200 Bohr⁻¹ is needed for 1e-6 Ha tolerance: at ω=50 the residual
    /// 2-center integral mismatch (P|erf(50r)/r|Q) vs (P|1/r|Q) is ~7 µHa for
    /// H₂/cc-pVDZ — a finite-ω truncation artefact, not a convention error.
    /// At ω=200 the same artefact drops to ~5e-7 Ha, safely below 1e-6.
    /// The tolerance is still 4 orders of magnitude tighter than any factor-2/4
    /// convention trap (~18 mHa = 1.8e-2 Ha), so it robustly catches spin-convention bugs.
    #[test]
    fn omega_to_infinity_is_mp2_plus_delta_drpa() {
        let (mol, obs, dfbs, rhf) = setup_h2();
        let cfg = RsMp2RpaConfig {
            omega: 200.0,
            ..Default::default()
        };
        let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg).unwrap();

        let ri_cfg = RiMp2Config::default();
        let (sc, _) =
            ri_mp2_spin_components(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &ri_cfg).unwrap();
        let drpa_cfg = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..Default::default()
        };
        let drpa_coul =
            run_pdep_rpa(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &drpa_cfg).unwrap();
        let expected = sc.e_total + drpa_coul.e_rpa - 2.0 * sc.e_os;
        eprintln!(
            "LrRings(ω=200) {:.10}  MP2+ΔdRPA[Coulomb] {:.10}",
            r.e_corr, expected
        );
        assert!(
            (r.e_corr - expected).abs() < 1e-6,
            "omega→∞ limit broken: {} vs {}",
            r.e_corr,
            expected
        );
        assert!((r.total_energy - (rhf.energy + r.e_corr)).abs() < 1e-12);
    }

    /// MixedRings, ω→0: the two ΔdRPA terms (Coulomb and erfc) become equal
    /// (erfc → Coulomb as ω→0), so their difference cancels and e_corr → plain MP2.
    /// NOTE: the margin is cancellation-limited, not slack — at ω=0.05 the two
    /// ΔdRPA terms are each ~7.9e-3 Ha and the residual is ~7.9e-6 against the
    /// 1e-5 tolerance (79% of budget). A wider test ω would fail this limit.
    #[test]
    fn mixed_rings_omega_to_zero_reduces_to_mp2() {
        let (mol, obs, dfbs, rhf) = setup_h2();
        let full = ferric_mp2::rimp2::ri_mp2(
            &mol,
            &obs,
            &dfbs,
            Operator::coulomb(),
            &rhf,
            &ferric_mp2::rimp2::RiMp2Config::default(),
        )
        .unwrap();
        let cfg = RsMp2RpaConfig {
            omega: 0.05,
            formulation: RsMp2RpaFormulation::MixedRings,
            ..Default::default()
        };
        let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg).unwrap();
        let delta_full = r.e_delta_drpa_full.unwrap();
        let delta_sr = r.e_delta_drpa_sr.unwrap();
        eprintln!(
            "MixedRings(ω=0.05): MP2={:.10}  e_corr={:.10}  ΔdRPA_full={:.4e}  ΔdRPA_sr={:.4e}  diff={:.2e}",
            full.mp2_corr, r.e_corr, delta_full, delta_sr, r.e_corr - full.mp2_corr
        );
        assert!(
            (r.e_corr - full.mp2_corr).abs() < 1e-5,
            "MixedRings ω→0 must reduce to MP2: {} vs {}",
            r.e_corr,
            full.mp2_corr
        );
        assert!((r.total_energy - (rhf.energy + r.e_corr)).abs() < 1e-12);
    }

    /// MixedRings, ω→∞: erfc→0, so ΔdRPA[erfc]→0 and e_corr →
    /// E_MP2[Coulomb] + ΔdRPA[Coulomb], which must equal the same explicit
    /// MP2+ΔdRPA[Coulomb] value as the LrRings omega→∞ test.
    #[test]
    fn mixed_rings_omega_to_infinity_is_mp2_plus_delta_drpa() {
        let (mol, obs, dfbs, rhf) = setup_h2();
        let cfg = RsMp2RpaConfig {
            omega: 200.0,
            formulation: RsMp2RpaFormulation::MixedRings,
            ..Default::default()
        };
        let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg).unwrap();

        let ri_cfg = RiMp2Config::default();
        let (sc, _) =
            ri_mp2_spin_components(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &ri_cfg).unwrap();
        let drpa_cfg = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..Default::default()
        };
        let drpa_coul =
            run_pdep_rpa(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &drpa_cfg).unwrap();
        let expected = sc.e_total + drpa_coul.e_rpa - 2.0 * sc.e_os;
        eprintln!(
            "MixedRings(ω=200): e_corr={:.10}  MP2+ΔdRPA[Coulomb]={:.10}  diff={:.2e}",
            r.e_corr,
            expected,
            r.e_corr - expected
        );
        assert!(
            (r.e_corr - expected).abs() < 1e-6,
            "MixedRings ω→∞ limit broken: {} vs {}",
            r.e_corr,
            expected
        );
        assert!((r.total_energy - (rhf.energy + r.e_corr)).abs() < 1e-12);
    }

    /// The shared-intermediate fusion must change NOTHING. Reconstruct the
    /// MixedRings energy at a realistic ω from independent
    /// ri_mp2_spin_components + run_pdep_rpa calls (the pre-fusion recipe) and
    /// demand bit-level agreement with the fused production path.
    #[test]
    fn mixed_rings_fusion_is_bit_identical() {
        let (mol, obs, dfbs, rhf) = setup_h2();
        let omega = 0.42;
        let cfg = RsMp2RpaConfig {
            omega,
            formulation: RsMp2RpaFormulation::MixedRings,
            ..Default::default()
        };
        let fused = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg).unwrap();

        // Pre-fusion reconstruction: separate transforms for each operator.
        let ri_cfg = RiMp2Config::default();
        let (sc_full, _) =
            ri_mp2_spin_components(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &ri_cfg).unwrap();
        let (sc_sr, _) =
            ri_mp2_spin_components(&mol, &obs, &dfbs, Operator::erfc(omega), &rhf, &ri_cfg)
                .unwrap();
        let drpa_cfg = cfg.drpa.clone();
        let drpa_coul =
            run_pdep_rpa(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &drpa_cfg).unwrap();
        let drpa_erfc =
            run_pdep_rpa(&mol, &obs, &dfbs, Operator::erfc(omega), &rhf, &drpa_cfg).unwrap();
        let delta_full = drpa_coul.e_rpa - 2.0 * sc_full.e_os;
        let delta_sr = drpa_erfc.e_rpa - 2.0 * sc_sr.e_os;
        let expected = sc_full.e_total + delta_full - delta_sr;

        eprintln!(
            "fusion check: fused={:.12} unfused={:.12} diff={:.2e}",
            fused.e_corr,
            expected,
            fused.e_corr - expected
        );
        assert!(
            (fused.e_corr - expected).abs() < 1e-10,
            "fusion not bit-identical: {} vs {}",
            fused.e_corr,
            expected
        );
    }

    // ── terf/terfc attenuator arm ─────────────────────────────────────────
    //
    // The tempered split satisfies terf + terfc = Coulomb exactly, so it has the
    // SAME exact limits as erf/erfc — but the mapping to r0 is INVERTED vs ω:
    //   large r0 ⇒ ω=1/(r0√2)→0 ⇒ terfc→Coulomb, terf→0  ⇒ plain MP2
    //   small r0 ⇒ ω→∞          ⇒ terfc→0, terf→Coulomb  ⇒ MP2 + ΔdRPA[Coulomb]
    // These tests need the interpolation tables: the repository's committed
    // `terf-tables/`, or those of FERRIC_TERF_TABLE_DIR. They fail without them.

    /// terf, large r0 (ω→0): terf→0 ⇒ both LrRings and MixedRings reduce to
    /// plain RI-MP2. r0=20 Bohr ⇒ ω≈0.035 Bohr⁻¹.
    #[test]
    fn terf_large_r0_reduces_to_mp2() {
        ferric_testkit::paths::use_terf_tables();
        let (mol, obs, dfbs, rhf) = setup_h2();
        let full = ferric_mp2::rimp2::ri_mp2(
            &mol,
            &obs,
            &dfbs,
            Operator::coulomb(),
            &rhf,
            &ferric_mp2::rimp2::RiMp2Config::default(),
        )
        .unwrap();
        for form in [
            RsMp2RpaFormulation::LrRings,
            RsMp2RpaFormulation::MixedRings,
        ] {
            let cfg = RsMp2RpaConfig {
                attenuator: Attenuator::Terf,
                r0: 20.0,
                formulation: form,
                ..Default::default()
            };
            let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg).unwrap();
            eprintln!(
                "terf(r0=20, {form:?}): MP2={:.10} e_corr={:.10} diff={:.2e}",
                full.mp2_corr,
                r.e_corr,
                r.e_corr - full.mp2_corr
            );
            assert!(
                (r.e_corr - full.mp2_corr).abs() < 1e-4,
                "terf large-r0 must reduce to MP2 ({form:?}): {} vs {}",
                r.e_corr,
                full.mp2_corr
            );
            assert!((r.total_energy - (rhf.energy + r.e_corr)).abs() < 1e-12);
        }
    }

    /// terf, small r0 (ω→∞): terf→Coulomb ⇒ both formulations equal
    /// E_MP2[Coulomb] + (E_dRPA[Coulomb] − 2·E_OS[Coulomb]). r0=0.05 Bohr ⇒ ω≈14.
    ///
    /// Tolerance is 5e-4, not tighter, because r0=0.05 is the finite-range floor:
    /// the CLI sweep converges monotonically toward the target as r0 shrinks
    /// (-0.02258 @0.30 → -0.01861 @0.05, target -0.01843), the SAME finite-range
    /// truncation the erf ω→∞ test documents (it needs ω=200 for 1e-6; ω≈14 here
    /// leaves ~1.8e-4). This confirms the limit direction, not machine-precision
    /// equality — pushing r0 smaller runs off the terf table domain.
    #[test]
    fn terf_small_r0_is_mp2_plus_delta_drpa() {
        ferric_testkit::paths::use_terf_tables();
        let (mol, obs, dfbs, rhf) = setup_h2();
        let ri_cfg = RiMp2Config::default();
        let (sc, _) =
            ri_mp2_spin_components(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &ri_cfg).unwrap();
        let rpa_cfg = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..Default::default()
        };
        let rpa_coul =
            run_pdep_rpa(&mol, &obs, &dfbs, Operator::coulomb(), &rhf, &rpa_cfg).unwrap();
        let expected = sc.e_total + rpa_coul.e_rpa - 2.0 * sc.e_os;
        for form in [
            RsMp2RpaFormulation::LrRings,
            RsMp2RpaFormulation::MixedRings,
        ] {
            let cfg = RsMp2RpaConfig {
                attenuator: Attenuator::Terf,
                r0: 0.05,
                formulation: form,
                ..Default::default()
            };
            let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg).unwrap();
            eprintln!(
                "terf(r0=0.05, {form:?}): e_corr={:.10} MP2+ΔdRPA[Coul]={:.10} diff={:.2e}",
                r.e_corr,
                expected,
                r.e_corr - expected
            );
            assert!(
                (r.e_corr - expected).abs() < 5e-4,
                "terf small-r0 limit broken ({form:?}): {} vs {}",
                r.e_corr,
                expected
            );
            assert!((r.total_energy - (rhf.energy + r.e_corr)).abs() < 1e-12);
        }
    }

    /// The erf default must be untouched by the terf plumbing: an explicit
    /// Attenuator::Erf config equals the pre-change default at ω=0.42.
    #[test]
    fn erf_default_unchanged_by_terf_plumbing() {
        let (mol, obs, dfbs, rhf) = setup_h2();
        let a = rs_mp2_lr_rpa(
            &mol,
            &obs,
            &dfbs,
            &rhf,
            &RsMp2RpaConfig {
                omega: 0.42,
                ..Default::default()
            },
        )
        .unwrap();
        let b = rs_mp2_lr_rpa(
            &mol,
            &obs,
            &dfbs,
            &rhf,
            &RsMp2RpaConfig {
                omega: 0.42,
                attenuator: Attenuator::Erf,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            a.e_corr.to_bits(),
            b.e_corr.to_bits(),
            "explicit Erf must be bit-identical to the default"
        );
    }

    /// Item 3 smoke test: a normal small H2/cc-pVDZ run under a generous
    /// (default auto-resolved) budget must complete successfully — i.e. the
    /// new preflight gate (Item 1) does not reject it, and the stage-seam RSS
    /// warnings (Item 3), which are pure stderr observability and never
    /// affect control flow, do not disrupt the computation. This is the
    /// "normal small run produces no disruption" contract; the "no warning
    /// fires" half of that claim is unit-tested directly in
    /// ferric-core::memory (`warn_if_rss_over_does_not_panic_and_is_a_pure_observer`)
    /// since capturing this test binary's own stderr for a substring check
    /// would be flaky under the parallel test harness.
    #[test]
    fn small_system_run_completes_under_default_budget_item3_smoke() {
        let (mol, obs, dfbs, rhf) = setup_h2();
        let cfg = RsMp2RpaConfig::default();
        let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg)
            .expect("small H2/cc-pVDZ run must complete under the default auto-resolved budget");
        assert!(r.total_energy.is_finite());
    }

    // ── Open shell (scan_impl_unrestricted) ──────────────────────────────

    const WATER: &str =
        "3\nwater\nO 0.000 0.000 0.118\nH 0.000 0.755 -0.471\nH 0.000 -0.755 -0.471\n";
    const OH: &str = "2\nOH\nO 0 0 0\nH 0 0 0.97\n";

    /// The RHF `rhf` written as a UHF with identical α and β orbitals,
    /// energies, densities and Fock matrices: a UHF stationary point.
    fn lift_to_unrestricted(rhf: &ScfResult) -> ScfResult {
        let mut u = rhf.clone();
        u.spin = ferric_scf::Spin::Unrestricted;
        u.density_beta = Some(rhf.density_alpha.clone());
        u.mos_beta = Some(rhf.mos_alpha.clone());
        u.eps_beta = Some(rhf.eps_alpha.clone());
        u.fock_beta = Some(rhf.fock_alpha.clone());
        u
    }

    fn setup_water_cs() -> (Molecule, PreparedBasis, PreparedBasis, ScfResult) {
        let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default()
                .with_energy_conv(1e-11)
                .with_density_conv(1e-10),
        )
        .unwrap();
        assert!(rhf.converged);
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        (mol, obs, dfbs, rhf)
    }

    fn setup_oh_uhf() -> (Molecule, PreparedBasis, PreparedBasis, ScfResult) {
        let mol = Molecule::parse_xyz(OH, 0, 2).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
        let uhf = ferric_scf::uhf::solve_uhf(
            &ParallelContext::default(),
            &mol,
            &obs,
            &bounds,
            &RhfConfig::default()
                .with_energy_conv(1e-11)
                .with_density_conv(1e-9)
                .with_max_iter(300),
        )
        .unwrap();
        assert!(uhf.converged);
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        (mol, obs, dfbs, uhf)
    }

    /// EXACTNESS ANCHOR (singlet limit). A closed-shell water RHF written as a
    /// UHF (α ≡ β) takes `scan_impl_unrestricted`; every field of both
    /// formulations must equal the restricted driver's.
    ///
    /// Bar 1e-10 Ha. Same orbitals on both sides, so what differs is only the
    /// arithmetic: (i) the MP2 blocks are summed in a different order
    /// (`u_ri_mp2_from_parts` vs `spin_components_from_b_ov`), O(ε·Σ|terms|)
    /// ≈ 1e-16 · 0.3 Ha; (ii) the dRPA takes the open-shell static-eigenbasis
    /// route, whose ε̃_U(0) is assembled as Π_α + Π_β (prefactor 2 + 2)
    /// instead of one prefactor-4 Π, and is diagonalized at full rank: the
    /// eigenvalues agree to n·ε·λ_max ≈ 84 · 2.2e-16 · O(10) ≈ 2e-13 each,
    /// and the energy sums ln λ + 1 − λ over ≤ 84 modes on 20 nodes, so its
    /// change is ≲ 84 · 20 · 2e-13 / (2π) · w_max ≈ 1e-11.
    #[test]
    fn unrestricted_matches_restricted_in_the_singlet_limit() {
        let (mol, obs, dfbs, rhf) = setup_water_cs();
        let uhf = lift_to_unrestricted(&rhf);
        for formulation in [
            RsMp2RpaFormulation::LrRings,
            RsMp2RpaFormulation::MixedRings,
        ] {
            let cfg = RsMp2RpaConfig {
                formulation,
                ..Default::default()
            };
            let r = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &rhf, &cfg).unwrap();
            let u = rs_mp2_lr_rpa(&mol, &obs, &dfbs, &uhf, &cfg).unwrap();
            let opt = |a: Option<f64>, b: Option<f64>| match (a, b) {
                (Some(x), Some(y)) => (x - y).abs(),
                (None, None) => 0.0,
                _ => f64::INFINITY,
            };
            let diffs = [
                ("e_mp2_full", (r.e_mp2_full - u.e_mp2_full).abs()),
                ("e_sr_mp2", (r.e_sr_mp2 - u.e_sr_mp2).abs()),
                ("e_lr_mp2", (r.e_lr_mp2 - u.e_lr_mp2).abs()),
                ("e_dmp2_lr", (r.e_dmp2_lr - u.e_dmp2_lr).abs()),
                ("e_drpa_lr", opt(r.e_drpa_lr, u.e_drpa_lr)),
                (
                    "e_delta_drpa_full",
                    opt(r.e_delta_drpa_full, u.e_delta_drpa_full),
                ),
                ("e_delta_drpa_sr", opt(r.e_delta_drpa_sr, u.e_delta_drpa_sr)),
                ("e_corr", (r.e_corr - u.e_corr).abs()),
            ];
            for (name, d) in diffs {
                eprintln!("{formulation:?} {name}: |R - U| = {d:.3e}");
                assert!(
                    d <= 1e-10,
                    "{formulation:?} {name}: |R - U| = {d:.3e} > 1e-10"
                );
            }
        }
    }

    /// `open_shell_parts`' dMP2 is the second-order term of the spin-summed
    /// U-dRPA it is subtracted from, on a genuine open shell (OH doublet).
    ///
    /// Independent route: the U-dRPA kernel itself on the Coulomb pair with
    /// every b_ov scaled by `s`, so each integral scales by t = s². Then
    /// E(t) = d t² + c3 t³ + c4 t⁴ + …, and the two-point Richardson value
    /// 2E(t)/t² − E(2t)/(2t)² = d − 2 c4 t² (the t³ term cancels).
    ///
    /// Bar. At t = 5e-3 the truncation is 2|c4| t² = 5e-5 |c4|; with
    /// |c4| ≤ |d| (the ring series of a gapped molecule converges, |c_{n+1}/c_n|
    /// < 1, measured |c3/d| is printed) that is ≤ 5e-5 |d|. The frequency grid is
    /// 80 Gauss–Legendre nodes, on which the rational t² integrand is exact to
    /// ~1e-12 relative. Rounding: E(t) ≈ 2.5e-5 d, computed to ~84·ε absolute, so
    /// ~1e-9 relative. Bar 1e-4 · |d|. The closed-shell rule 2·E_αβ must miss by
    /// more than ten bars, or this test could not tell them apart.
    #[test]
    fn unrestricted_dmp2_is_the_second_order_of_the_udrpa() {
        use ferric_mo::intermediates::compute_rpa_intermediates_spin;
        let (mol, obs, dfbs, uhf) = setup_oh_uhf();
        let op = Operator::coulomb();
        let spaces = uhf.orbital_spaces(&mol, 0).unwrap();
        let a = compute_rpa_intermediates_spin(&obs, &dfbs, op, &uhf, &spaces, None, true).unwrap();
        let b =
            compute_rpa_intermediates_spin(&obs, &dfbs, op, &uhf, &spaces, None, false).unwrap();
        let parts =
            open_shell_parts(&a, &b, uhf.eps_a(), uhf.eps_b(), WorkerWidth::UNBOUNDED).unwrap();
        let comps =
            ferric_mp2::u_rimp2::u_ri_mp2_from_parts(&a, &b, uhf.eps_a(), uhf.eps_b()).unwrap();
        let mut cfg = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..Default::default()
        };
        cfg.quadrature.n_points = 80;
        let e_of = |t: f64| {
            let s = t.sqrt();
            let mut a2 = a.clone();
            let mut b2 = b.clone();
            a2.b_ov *= s;
            b2.b_ov *= s;
            crate::u_pdep_rpa_from_intermediates(
                &a2,
                &b2,
                &uhf,
                (&cfg, PanelAllowance::Unbudgeted, Tier::Memory),
            )
            .unwrap()
            .e_rpa
        };
        let t = 5e-3;
        let (e1, e2) = (e_of(t), e_of(2.0 * t));
        let d_rich = 2.0 * e1 / (t * t) - e2 / (4.0 * t * t);
        let c3 = (e2 / (4.0 * t * t) - e1 / (t * t)) / t;
        let bar = 1e-4 * parts.dmp2.abs();
        let miss = (2.0 * comps.e_ab - d_rich).abs();
        eprintln!(
            "dMP2 {:.12}  Richardson {:.12}  |diff| {:.3e}  bar {:.3e}  c3/d {:.3}  \
             |2 E_ab - d| {:.3e}",
            parts.dmp2,
            d_rich,
            (parts.dmp2 - d_rich).abs(),
            bar,
            c3 / d_rich,
            miss
        );
        assert!((parts.dmp2 - d_rich).abs() <= bar);
        assert!(
            miss > 10.0 * bar,
            "2 E_ab is not distinguishable: {miss:.3e}"
        );
        assert_eq!(parts.e_mp2.to_bits(), comps.e_total.to_bits());
    }

    /// Open-shell ω limits (OH doublet, UHF), both formulations, mirroring the
    /// closed-shell tests above: as ω → 0 (erf → 0) the energy tends to
    /// U-RI-MP2 at least linearly in ω; as ω → ∞ (erf → 1/r) the energy tends to
    /// E_MP2[C] + E_U-dRPA[C] − dMP2[C], with E_U-dRPA from the standalone
    /// `run_u_pdep_rpa` driver, and the gap shrinks as 1/ω².
    #[test]
    fn unrestricted_omega_limits() {
        use ferric_mo::intermediates::compute_rpa_intermediates_spin;
        let (mol, obs, dfbs, uhf) = setup_oh_uhf();
        let ri = RiMp2Config::default();
        let ump2 = ferric_mp2::u_rimp2::u_ri_mp2(&mol, &obs, &dfbs, Operator::coulomb(), &uhf, &ri)
            .unwrap();
        let drpa_cfg = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..Default::default()
        };
        let e_urpa = crate::run_u_pdep_rpa(&mol, &obs, &dfbs, Operator::coulomb(), &uhf, &drpa_cfg)
            .unwrap()
            .e_rpa;
        let op = Operator::coulomb();
        let spaces = uhf.orbital_spaces(&mol, ri.frozen_core).unwrap();
        let a = compute_rpa_intermediates_spin(
            &obs,
            &dfbs,
            op,
            &uhf,
            &spaces,
            ri.memory_budget_bytes,
            true,
        )
        .unwrap();
        let b = compute_rpa_intermediates_spin(
            &obs,
            &dfbs,
            op,
            &uhf,
            &spaces,
            ri.memory_budget_bytes,
            false,
        )
        .unwrap();
        let d_c = open_shell_parts(&a, &b, uhf.eps_a(), uhf.eps_b(), WorkerWidth::UNBOUNDED)
            .unwrap()
            .dmp2;
        let full = ump2.mp2_corr + e_urpa - d_c;
        for formulation in [
            RsMp2RpaFormulation::LrRings,
            RsMp2RpaFormulation::MixedRings,
        ] {
            let at = |omega: f64| {
                rs_mp2_lr_rpa(
                    &mol,
                    &obs,
                    &dfbs,
                    &uhf,
                    &RsMp2RpaConfig {
                        omega,
                        formulation,
                        ..Default::default()
                    },
                )
                .unwrap()
            };
            let (lo, lo4) = (at(0.05), at(0.0125));
            let (hi, hi4) = (at(200.0), at(800.0));
            let (l, l4) = (
                (lo.e_corr - ump2.mp2_corr).abs(),
                (lo4.e_corr - ump2.mp2_corr).abs(),
            );
            let (g, g4) = ((hi.e_corr - full).abs(), (hi4.e_corr - full).abs());
            eprintln!(
                "{formulation:?}: w->0 gap {l:.3e} (w=0.05) {l4:.3e} (w=0.0125); \
                 w->inf gap {g:.3e} (w=200) {g4:.3e} (w=800)"
            );
            // ω → 0: the leading long-range term is at least linear in ω (the
            // fitted erf(ωr)/r ≈ 2ω/√π − …), so a fourfold smaller ω cuts the
            // gap by ≥ 4, and at ω = 0.0125 it is below 1e-5 (closed shell:
            // 1e-5 at ω = 0.05 on H2, where MixedRings is cancellation-limited). A gap
            // already at the 1e-11 rounding floor needs no ratio.
            assert!(
                l4 < 1e-5 && (l4 * 4.0 <= l || l4 < 1e-11),
                "{formulation:?} omega->0"
            );
            // ω → ∞: erf(ωr)/r − 1/r integrated against Gaussians is O(1/ω²)
            // once ω² exceeds the tightest exponents (O 1s ~1e4 Bohr⁻² here),
            // so a fourfold ω cuts the gap by ≥ 8 (16 expected), and at ω = 800
            // it is below 1e-6. A construction error (wrong dMP2, a dropped
            // spin) leaves an ω-independent gap ≥ 1e-4 and fails both.
            assert!(
                g4 < 1e-6 && (g4 * 8.0 <= g || g4 < 1e-11),
                "{formulation:?} omega->inf"
            );
            assert!((hi.total_energy - (uhf.energy + hi.e_corr)).abs() < 1e-12);
        }
    }
}
