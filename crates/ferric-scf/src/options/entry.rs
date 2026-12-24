//! The Python SCF entry points' keyword policy: one function from their
//! already-parsed keyword arguments to an [`ScfOptions`].
//!
//! `run_rhf`, `run_uhf`, `run_rohf` (Hartree-Fock) and `run_dft`,
//! `run_uks`, `run_roks` (Kohn-Sham) each parse their own surface syntax
//! (strings, PyO3 objects) into typed values, in the order that fixes which
//! error a call with several bad keywords raises, collect them in an
//! [`ScfKwargs`], and call [`ScfEntryPoint::options`]. That function is the
//! one place the per-entry-point policy lives: the omitted J/K settings
//! ([`crate::scf_jk::defaults`]), the required functional, and which knobs an entry point refuses because its solver cannot honour
//! them ([`ScfEntryPoint::refused`], each with its reason). The rows of the
//! per-frontend default table in [`crate::options`] are this function.
//!
//! A refused knob never reaches the solver: the Python signatures do not
//! offer it, and [`ScfEntryPoint::options`] returns an [`EntryOptionError`]
//! if one is set anyway, so the entry point never accepts a knob and drops
//! it. An accepted knob always reaches `RhfConfig`; what the solver then
//! does with it is the solver's rule, and a few accelerators have run-time
//! gates that decline a step for some functionals, with the SCF continuing
//! on DIIS: `aurora` below the validated exact-exchange fraction
//! (`aurora::MIN_VALIDATED_EXCHANGE_FRACTION`, so pure functionals), and
//! `trah_trigger` for meta-GGAs and range-separated hybrids (RHF/RKS and
//! UHF/UKS), `soscf` for range-separated hybrids (UHF/UKS) and meta-GGAs
//! (ROHF/ROKS).

use std::fmt;

use ndarray::Array2;

use crate::ladder::DF_GUESS_CLOSED_SHELL;

use super::{AuxBasis, Guess, KBuilderKind, ScfOptions, Stability, TrahTrigger};
use crate::df_j::RiJTask;
use crate::scf_jk::defaults::{omitted_jk, ReferenceClass};

/// One of the six Python molecular SCF entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfEntryPoint {
    /// `run_rhf`: closed-shell Hartree-Fock (`solve_rhf`).
    Rhf,
    /// `run_uhf`: unrestricted Hartree-Fock (`solve_uhf`).
    Uhf,
    /// `run_rohf`: restricted open-shell Hartree-Fock (`solve_rohf`).
    Rohf,
    /// `run_dft`: closed-shell Kohn-Sham (`solve_rhf` with `xc`, through
    /// `ksdft_ladder`).
    Dft,
    /// `run_uks`: unrestricted Kohn-Sham (`solve_uhf` with `xc`).
    Uks,
    /// `run_roks`: restricted open-shell Kohn-Sham (`solve_rohf` with `xc`).
    Roks,
}

/// A keyword an entry point may refuse (see [`ScfEntryPoint::refused`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScfKnob {
    /// `diis=` ([`ScfKwargs::diis_flavor`]).
    Diis,
    /// `smearing_sigma=`.
    SmearingSigma,
    /// `soscf=`.
    Soscf,
    /// `aurora=`.
    Aurora,
    /// `trah_trigger=`.
    TrahTrigger,
    /// `stability_descent=`, with the limits of its eigensolve
    /// (`stability_max_iter=`, `stability_max_subspace=`; the binding writes
    /// those to `RhfConfig::stability_limits` itself).
    StabilityDescent,
    /// `mom_reference=`.
    MomReference,
    /// `symmetry=` / `irrep_nelec=`.
    Symmetry,
    /// `functional=`.
    Functional,
    /// The `grid_*` keywords ([`ScfKwargs::dft_grid`]).
    DftGrid,
    /// `dispersion=` ([`ScfKwargs::dispersion`]): a post-SCF correction,
    /// not an `ScfOptions` field, listed so the refusal table covers every
    /// keyword of the six signatures.
    Dispersion,
    /// `df_guess=` ([`ScfKwargs::df_guess`]): the DF pre-stage, decided by
    /// `ladder::DfGuessPlan` rather than lowered into `ScfOptions`.
    DfGuess,
    /// `rsh_sr_exchange=` ([`ScfKwargs::rsh_sr_exchange`]).
    RshSrExchange,
    /// `screening=` ([`ScfKwargs::screening`]).
    Screening,
    /// `rsh_lr_exchange=` ([`ScfKwargs::rsh_lr_exchange`]).
    RshLrExchange,
    /// `rsh_lr_anchor=` / `rsh_lr_anchor_threshold=`
    /// ([`ScfKwargs::rsh_lr_anchor`]).
    RshLrAnchor,
    /// `rsh_sr_ace=` ([`ScfKwargs::rsh_sr_ace`]).
    RshSrAce,
}

/// Every [`ScfKnob`], for checks that walk them all.
pub const ALL_SCF_KNOBS: [ScfKnob; 17] = [
    ScfKnob::Diis,
    ScfKnob::SmearingSigma,
    ScfKnob::Soscf,
    ScfKnob::Aurora,
    ScfKnob::TrahTrigger,
    ScfKnob::StabilityDescent,
    ScfKnob::MomReference,
    ScfKnob::Symmetry,
    ScfKnob::Functional,
    ScfKnob::DftGrid,
    ScfKnob::Dispersion,
    ScfKnob::DfGuess,
    ScfKnob::RshSrExchange,
    ScfKnob::Screening,
    ScfKnob::RshLrExchange,
    ScfKnob::RshLrAnchor,
    ScfKnob::RshSrAce,
];

impl ScfKnob {
    /// The Python keyword parameters this knob is spelled as.
    pub fn python_names(self) -> &'static [&'static str] {
        match self {
            ScfKnob::Diis => &["diis"],
            ScfKnob::SmearingSigma => &["smearing_sigma"],
            ScfKnob::Soscf => &["soscf"],
            ScfKnob::Aurora => &["aurora"],
            ScfKnob::TrahTrigger => &["trah_trigger"],
            ScfKnob::StabilityDescent => &[
                "stability_descent",
                "stability_max_iter",
                "stability_max_subspace",
            ],
            ScfKnob::MomReference => &["mom_reference"],
            ScfKnob::Symmetry => &["symmetry", "irrep_nelec"],
            ScfKnob::Functional => &["functional"],
            ScfKnob::DftGrid => &[
                "grid_radial",
                "grid_angular",
                "grid_prune",
                "grid_weight_cut",
                "grid_partition",
            ],
            ScfKnob::Dispersion => &["dispersion"],
            ScfKnob::DfGuess => &["df_guess"],
            ScfKnob::RshSrExchange => &["rsh_sr_exchange"],
            ScfKnob::Screening => &["screening"],
            ScfKnob::RshLrExchange => &["rsh_lr_exchange"],
            ScfKnob::RshLrAnchor => &["rsh_lr_anchor", "rsh_lr_anchor_threshold"],
            ScfKnob::RshSrAce => &["rsh_sr_ace"],
        }
    }

    /// Whether `kw` sets this knob (`symmetry=False` with no `irrep_nelec`
    /// is unset).
    fn is_set(self, kw: &ScfKwargs<'_>) -> bool {
        match self {
            ScfKnob::Diis => kw.diis_flavor.is_some(),
            ScfKnob::SmearingSigma => kw.smearing_sigma.is_some(),
            ScfKnob::Soscf => kw.soscf.is_some(),
            ScfKnob::Aurora => kw.aurora.is_some(),
            ScfKnob::TrahTrigger => kw.trah_trigger.is_some(),
            ScfKnob::StabilityDescent => kw.stability_descent.is_some(),
            ScfKnob::MomReference => kw.mom_reference.is_some(),
            ScfKnob::Symmetry => kw.symmetry || kw.irrep_nelec.is_some(),
            ScfKnob::Functional => kw.functional.is_some(),
            ScfKnob::DftGrid => kw.dft_grid.is_some(),
            ScfKnob::Dispersion => kw.dispersion,
            ScfKnob::DfGuess => kw.df_guess,
            ScfKnob::RshSrExchange => kw.rsh_sr_exchange.is_some(),
            ScfKnob::Screening => kw.screening.is_some(),
            ScfKnob::RshLrExchange => kw.rsh_lr_exchange.is_some(),
            ScfKnob::RshLrAnchor => kw.rsh_lr_anchor.is_some(),
            ScfKnob::RshSrAce => kw.rsh_sr_ace.is_some(),
        }
    }
}

const DIIS_RHF_ONLY: &str =
    "the open-shell solvers extrapolate with Pulay DIIS only (RhfConfig::diis_flavor is read by \
     solve_rhf alone)";
const SMEARING_RHF_ONLY: &str =
    "Fermi smearing (RhfConfig::smearing_sigma) is implemented in solve_rhf only";
const AURORA_RHF_ONLY: &str =
    "the AURORA accelerator (RhfConfig::aurora) is implemented in solve_rhf only";
const SYMMETRY_OPEN: &str =
    "the point-group-blocked open-shell solves (ferric_scf::symmetric_open) return their own \
     frame-aware results and take a per-spin irrep_nelec, which have no Python binding yet";
const TRAH_NOT_ROHF: &str =
    "solve_rohf has no TRAH step (RhfConfig::trah_trigger is read by solve_rhf and solve_uhf)";
const STABILITY_NOT_ROHF: &str =
    "there is no restricted-open-shell orbital-Hessian stability analysis \
     (stability::StabilitySkip::Rohf), so no descent";
const MOM_REFERENCE_UHF_ONLY: &str =
    "mom_reference = \"initial\" is implemented for UHF/UKS only (mom::check_reference), and \
     \"previous\" is already the default";
const LADDER_OWNS: &str =
    "run_dft solves through ksdft_ladder, whose rungs set diis_flavor, newton_trigger and \
     smearing_sigma themselves";
const HF_NO_FUNCTIONAL: &str = "Hartree-Fock has no exchange-correlation functional";
const HF_NO_GRID: &str = "Hartree-Fock has no Kohn-Sham integration grid";
const HF_NO_DISPERSION: &str =
    "a dispersion correction is parameterised per functional; Hartree-Fock has none";
const DISPERSION_RESULT: &str =
    "UhfResult has no e_scf / e_dispersion / dispersion_model fields to report a dispersion \
     correction in";

const HF_NO_RSH: &str = "Hartree-Fock has no range-separated exchange to split";
const RSH_SR_CLOSED_SHELL: &str =
    "the exact short-range exchange route is closed-shell RKS only (driver::refuse_exact_sr \
     refuses it in solve_uhf and solve_rohf)";
const RSH_LR_CLOSED_SHELL: &str =
    "the COSX and anchored long-range exchange routes are closed-shell RKS only \
     (rsh_lr::refuse_nondefault refuses them in solve_uhf and solve_rohf)";
const RSH_SR_ACE_CLOSED_SHELL: &str =
    "the compressed short-range exchange route is closed-shell RKS only \
     (rsh_lr::refuse_nondefault refuses it in solve_uhf and solve_rohf)";
const SCREENING_DFT_ONLY: &str =
    "only run_dft prepares its system for a chosen quartet bound so far \
     (system::prepare_screened); the CLI's [scf] screening reaches every solver";

impl ScfEntryPoint {
    /// The Python name (`"run_rhf"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            ScfEntryPoint::Rhf => "run_rhf",
            ScfEntryPoint::Uhf => "run_uhf",
            ScfEntryPoint::Rohf => "run_rohf",
            ScfEntryPoint::Dft => "run_dft",
            ScfEntryPoint::Uks => "run_uks",
            ScfEntryPoint::Roks => "run_roks",
        }
    }

    /// Kohn-Sham (`run_dft` / `run_uks` / `run_roks`).
    pub fn is_kohn_sham(self) -> bool {
        matches!(
            self,
            ScfEntryPoint::Dft | ScfEntryPoint::Uks | ScfEntryPoint::Roks
        )
    }

    /// The knobs this entry point refuses, each with the reason its solver
    /// cannot honour it. A sibling entry point takes each of them; every
    /// other [`ScfKwargs`] field is honoured by every entry point that
    /// offers it.
    pub fn refused(self) -> &'static [(ScfKnob, &'static str)] {
        use ScfKnob as K;
        match self {
            ScfEntryPoint::Rhf => &[
                (K::MomReference, MOM_REFERENCE_UHF_ONLY),
                (K::Functional, HF_NO_FUNCTIONAL),
                (K::DftGrid, HF_NO_GRID),
                (K::Dispersion, HF_NO_DISPERSION),
                (K::RshSrExchange, HF_NO_RSH),
                (K::Screening, SCREENING_DFT_ONLY),
                (K::RshLrExchange, HF_NO_RSH),
                (K::RshLrAnchor, HF_NO_RSH),
                (K::RshSrAce, HF_NO_RSH),
            ],
            ScfEntryPoint::Uhf => &[
                (K::Diis, DIIS_RHF_ONLY),
                (K::SmearingSigma, SMEARING_RHF_ONLY),
                (K::Aurora, AURORA_RHF_ONLY),
                (K::Symmetry, SYMMETRY_OPEN),
                (K::Functional, HF_NO_FUNCTIONAL),
                (K::DftGrid, HF_NO_GRID),
                (K::Dispersion, HF_NO_DISPERSION),
                (K::DfGuess, DF_GUESS_CLOSED_SHELL),
                (K::RshSrExchange, HF_NO_RSH),
                (K::Screening, SCREENING_DFT_ONLY),
                (K::RshLrExchange, HF_NO_RSH),
                (K::RshLrAnchor, HF_NO_RSH),
                (K::RshSrAce, HF_NO_RSH),
            ],
            ScfEntryPoint::Rohf => &[
                (K::Diis, DIIS_RHF_ONLY),
                (K::SmearingSigma, SMEARING_RHF_ONLY),
                (K::Aurora, AURORA_RHF_ONLY),
                (K::Symmetry, SYMMETRY_OPEN),
                (K::TrahTrigger, TRAH_NOT_ROHF),
                (K::StabilityDescent, STABILITY_NOT_ROHF),
                (K::MomReference, MOM_REFERENCE_UHF_ONLY),
                (K::Functional, HF_NO_FUNCTIONAL),
                (K::DftGrid, HF_NO_GRID),
                (K::Dispersion, HF_NO_DISPERSION),
                (K::DfGuess, DF_GUESS_CLOSED_SHELL),
                (K::RshSrExchange, HF_NO_RSH),
                (K::Screening, SCREENING_DFT_ONLY),
                (K::RshLrExchange, HF_NO_RSH),
                (K::RshLrAnchor, HF_NO_RSH),
                (K::RshSrAce, HF_NO_RSH),
            ],
            ScfEntryPoint::Dft => &[
                (K::Diis, LADDER_OWNS),
                (K::SmearingSigma, LADDER_OWNS),
                (K::Soscf, LADDER_OWNS),
                (K::MomReference, MOM_REFERENCE_UHF_ONLY),
            ],
            ScfEntryPoint::Uks => &[
                (K::Diis, DIIS_RHF_ONLY),
                (K::SmearingSigma, SMEARING_RHF_ONLY),
                (K::Aurora, AURORA_RHF_ONLY),
                (K::Symmetry, SYMMETRY_OPEN),
                (K::Dispersion, DISPERSION_RESULT),
                (K::DfGuess, DF_GUESS_CLOSED_SHELL),
                (K::RshSrExchange, RSH_SR_CLOSED_SHELL),
                (K::Screening, SCREENING_DFT_ONLY),
                (K::RshLrExchange, RSH_LR_CLOSED_SHELL),
                (K::RshLrAnchor, RSH_LR_CLOSED_SHELL),
                (K::RshSrAce, RSH_SR_ACE_CLOSED_SHELL),
            ],
            ScfEntryPoint::Roks => &[
                (K::Diis, DIIS_RHF_ONLY),
                (K::SmearingSigma, SMEARING_RHF_ONLY),
                (K::Aurora, AURORA_RHF_ONLY),
                (K::Symmetry, SYMMETRY_OPEN),
                (K::TrahTrigger, TRAH_NOT_ROHF),
                (K::StabilityDescent, STABILITY_NOT_ROHF),
                (K::MomReference, MOM_REFERENCE_UHF_ONLY),
                (K::Dispersion, DISPERSION_RESULT),
                (K::DfGuess, DF_GUESS_CLOSED_SHELL),
                (K::RshSrExchange, RSH_SR_CLOSED_SHELL),
                (K::Screening, SCREENING_DFT_ONLY),
                (K::RshLrExchange, RSH_LR_CLOSED_SHELL),
                (K::RshLrAnchor, RSH_LR_CLOSED_SHELL),
                (K::RshSrAce, RSH_SR_ACE_CLOSED_SHELL),
            ],
        }
    }

    /// The exchange-correlation functional this entry point solves with for
    /// a `functional=` of `given`: `None` (Hartree-Fock) for the HF entry
    /// points, `given` for the Kohn-Sham ones, where it is required.
    pub fn functional(self, given: Option<&str>) -> Result<Option<&str>, EntryOptionError> {
        match self {
            ScfEntryPoint::Rhf | ScfEntryPoint::Uhf | ScfEntryPoint::Rohf => Ok(None),
            ScfEntryPoint::Dft | ScfEntryPoint::Uks | ScfEntryPoint::Roks => given
                .map(Some)
                .ok_or(EntryOptionError::MissingFunctional(self)),
        }
    }

    /// The [`ScfOptions`] for a call of this entry point with `kw`. Pure.
    ///
    /// An unset (`None`) keyword keeps the `RhfConfig` default, except:
    ///
    /// * Omitted `df_j_aux` / `df_k_aux` are exact, for Hartree-Fock and
    ///   Kohn-Sham alike ([`crate::scf_jk::defaults`]).
    /// * `symmetry` and `irrep_nelec` lower as given; `irrep_nelec` never
    ///   turns symmetry on by itself.
    ///
    /// Errors: a knob of [`refused`](Self::refused) set, a Kohn-Sham entry
    /// point without a functional, `k_builder` next to a `df_k_aux` fit, or `run_dft` with `irrep_nelec` but
    /// not `symmetry` (its binding refuses that first, with its own
    /// message; `run_rhf`'s solve path refuses it).
    pub fn options(self, kw: ScfKwargs<'_>) -> Result<ScfOptions, EntryOptionError> {
        if let Some((knob, reason)) = self.refused().iter().find(|(k, _)| k.is_set(&kw)) {
            return Err(EntryOptionError::Refused {
                entry: self,
                knob: *knob,
                reason,
            });
        }
        let ScfKwargs {
            max_iter,
            energy_conv,
            density_conv,
            diis_size,
            diis_flavor,
            integral_thresh,
            k_builder,
            cosx,
            df_j_aux,
            df_k_aux,
            ri_j_precision,
            ri_k_precision,
            level_shift,
            mom_after_iter,
            mom_reference,
            smearing_sigma,
            soscf,
            guess,
            guess_basis,
            init_guess_density,
            external_potential,
            pcm,
            three_index_budget_bytes,
            stability_descent,
            symmetry,
            irrep_nelec,
            eri,
            relativistic,
            aurora,
            trah_trigger,
            functional,
            dft_grid,
            // Post-SCF (run_dft applies it after the SCF); only the refusal
            // check above reads it.
            dispersion: _,
            df_guess: _,
            rsh_sr_exchange,
            screening,
            rsh_lr_exchange,
            rsh_lr_anchor,
            rsh_sr_ace,
        } = kw;
        let xc = self.functional(functional)?.map(str::to_string);
        let symmetry = match self {
            // run_rhf lowers `irrep_nelec` without `symmetry` as given: its
            // solve path refuses it, after the refusals that come first
            // there (with_gradient, fock_hook).
            ScfEntryPoint::Rhf => Some(symmetry),
            ScfEntryPoint::Dft if irrep_nelec.is_some() && !symmetry => {
                return Err(EntryOptionError::IrrepNelecWithoutSymmetry(self));
            }
            ScfEntryPoint::Dft => Some(symmetry),
            // Refused above when set.
            _ => None,
        };
        let reference = ReferenceClass::of_functional(xc.as_deref());
        let mut options = ScfOptions {
            max_iter,
            energy_conv,
            density_conv,
            // No Python kwarg yet: the default (dp_max not gated).
            density_max_conv: None,
            diis_size,
            diis_flavor,
            integral_thresh,
            k_builder,
            cosx,
            df_j_aux,
            df_k_aux,
            ri_j_precision,
            ri_k_precision,
            level_shift,
            mom_after_iter,
            mom_reference,
            smearing_sigma,
            soscf,
            guess,
            guess_basis,
            init_guess_density,
            external_potential,
            pcm,
            three_index_budget_bytes,
            // The descent needs a stability verdict to act on, so the
            // keyword turns on both halves.
            stability: stability_descent.map(|d| {
                if d {
                    Stability::Descend
                } else {
                    Stability::Off
                }
            }),
            symmetry,
            irrep_nelec,
            eri,
            relativistic,
            aurora,
            trah_trigger,
            xc,
            dft_grid,
            // Not Python keywords.
            diis_switch_thresh: None,
            screening,
            rsh_sr_exchange,
            rsh_lr_exchange,
            rsh_lr_anchor,
            rsh_sr_ace,
            verbose: None,
        };
        // These entry points compute one energy, with or without its gradient.
        options
            .fill_omitted_jk(&omitted_jk(reference, RiJTask::Energy, "", None))
            .map_err(|reason| EntryOptionError::Contradiction {
                entry: self,
                reason,
            })?;
        Ok(options)
    }
}

/// The SCF keywords of the six entry points, already parsed into typed
/// values (`None` = not passed). A field an entry point does not offer stays
/// `None` (`false` for `symmetry`).
#[derive(Debug, Clone, Default)]
pub struct ScfKwargs<'a> {
    /// `max_iter=`.
    pub max_iter: Option<usize>,
    /// `energy_conv=`.
    pub energy_conv: Option<f64>,
    /// `density_conv=`.
    pub density_conv: Option<f64>,
    /// `diis_size=`.
    pub diis_size: Option<usize>,
    /// `diis=`.
    pub diis_flavor: Option<crate::diis::DiisFlavor>,
    /// `integral_thresh=`.
    pub integral_thresh: Option<f64>,
    /// `k_builder=` (parsed by [`KBuilderKind::parse`]).
    pub k_builder: Option<KBuilderKind>,
    /// The resolved `cosx_*` keywords (the default COSX settings when the
    /// entry point offers them and none is passed).
    pub cosx: Option<crate::cosx_k::CosxConfig>,
    /// `df_j_aux=`: a name parsed by [`AuxBasis::parse`], or a basis the
    /// caller built.
    pub df_j_aux: Option<AuxBasis>,
    /// `df_k_aux=`, as `df_j_aux`.
    pub df_k_aux: Option<AuxBasis>,
    /// `ri_j_precision=`.
    pub ri_j_precision: Option<crate::df_j::RiJPrecision>,
    /// `ri_k_precision=`.
    pub ri_k_precision: Option<crate::df_k::RiKPrecision>,
    /// `level_shift=`.
    pub level_shift: Option<f64>,
    /// `mom_after_iter=`.
    pub mom_after_iter: Option<usize>,
    /// `mom_reference=`.
    pub mom_reference: Option<crate::mom::MomReference>,
    /// `smearing_sigma=`.
    pub smearing_sigma: Option<f64>,
    /// `soscf=`.
    pub soscf: Option<bool>,
    /// `guess=`.
    pub guess: Option<Guess>,
    /// `guess_basis=` / `guess_projection=`.
    pub guess_basis: Option<crate::basis2::GuessBasis>,
    /// `dm0=` of the closed-shell entry points (the open-shell ones pass
    /// their per-spin `dm0` to the solver directly).
    pub init_guess_density: Option<Array2<f64>>,
    /// `point_charges=` / `smeared_charges=` / `external_field=`.
    pub external_potential: Option<ferric_core::external_potential::ExternalPotential>,
    /// `solvent=` / `pcm_lebedev_order=`.
    pub pcm: Option<ferric_pcm::PcmConfig>,
    /// `memory_budget_gb=` in bytes (`None` = auto-detect).
    pub three_index_budget_bytes: Option<usize>,
    /// `stability_descent=`.
    pub stability_descent: Option<bool>,
    /// `symmetry=`.
    pub symmetry: bool,
    /// `irrep_nelec=`.
    pub irrep_nelec: Option<Vec<(String, usize)>>,
    /// `eri=`.
    pub eri: Option<crate::incore_jk::EriMode>,
    /// `relativistic=`.
    pub relativistic: Option<crate::x2c::Relativistic>,
    /// `aurora=`.
    pub aurora: Option<bool>,
    /// `trah_trigger=`.
    pub trah_trigger: Option<TrahTrigger>,
    /// `functional=` (Kohn-Sham).
    pub functional: Option<&'a str>,
    /// The resolved `grid_*` keywords (Kohn-Sham; `None` = production grid).
    pub dft_grid: Option<ferric_dft::grid::AtomicGridConfig>,
    /// `dispersion=` was passed (`run_dft` only). Not lowered: the
    /// correction is applied after the SCF; this is here so
    /// [`ScfEntryPoint::refused`] covers every keyword of the signatures.
    pub dispersion: bool,
    /// `df_guess=` was passed (`run_rhf` / `run_dft` only). Not lowered:
    /// the binding decides the pre-stage with `ladder::DfGuessPlan`; this is
    /// here so [`ScfEntryPoint::refused`] covers every keyword.
    pub df_guess: bool,
    /// `rsh_sr_exchange=` (`run_dft` only).
    pub rsh_sr_exchange: Option<crate::RshSrExchange>,
    /// `screening=` (`run_dft` only; the binding also prepares its system
    /// for it).
    pub screening: Option<crate::screening::ScreeningKind>,
    /// `rsh_lr_exchange=` (`run_dft` only).
    pub rsh_lr_exchange: Option<crate::rsh_lr::RshLrExchange>,
    /// `rsh_lr_anchor=` with `rsh_lr_anchor_threshold=` (`run_dft` only).
    pub rsh_lr_anchor: Option<crate::rsh_lr::RshLrAnchor>,
    /// `rsh_sr_ace=` (`run_dft` only): the refresh interval.
    pub rsh_sr_ace: Option<usize>,
}

/// [`ScfEntryPoint::options`]'s refusal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntryOptionError {
    /// A knob of [`ScfEntryPoint::refused`] was set.
    Refused {
        /// The entry point.
        entry: ScfEntryPoint,
        /// The knob.
        knob: ScfKnob,
        /// Why its solver cannot honour it.
        reason: &'static str,
    },
    /// A Kohn-Sham entry point without a functional.
    MissingFunctional(ScfEntryPoint),
    /// Two J/K keywords that name different builders.
    Contradiction {
        /// The entry point.
        entry: ScfEntryPoint,
        /// The keywords and how to resolve them.
        reason: String,
    },
    /// `irrep_nelec` without `symmetry=True` (`run_dft`).
    IrrepNelecWithoutSymmetry(ScfEntryPoint),
}

impl fmt::Display for EntryOptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EntryOptionError::Refused {
                entry,
                knob,
                reason,
            } => write!(
                f,
                "{}: {} is not supported: {reason}",
                entry.name(),
                knob.python_names().join(" / ")
            ),
            EntryOptionError::MissingFunctional(entry) => {
                write!(
                    f,
                    "{}: a functional is required, for example functional=\"PBE\"",
                    entry.name()
                )
            }
            EntryOptionError::Contradiction { entry, reason } => {
                write!(f, "{}: {reason}", entry.name())
            }
            EntryOptionError::IrrepNelecWithoutSymmetry(entry) => {
                write!(f, "{}: irrep_nelec requires symmetry=True", entry.name())
            }
        }
    }
}

impl std::error::Error for EntryOptionError {}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [ScfEntryPoint; 6] = [
        ScfEntryPoint::Rhf,
        ScfEntryPoint::Uhf,
        ScfEntryPoint::Rohf,
        ScfEntryPoint::Dft,
        ScfEntryPoint::Uks,
        ScfEntryPoint::Roks,
    ];

    fn ks_kw() -> ScfKwargs<'static> {
        ScfKwargs {
            functional: Some("PBE"),
            ..ScfKwargs::default()
        }
    }

    fn base(entry: ScfEntryPoint) -> ScfKwargs<'static> {
        if entry.is_kohn_sham() {
            ks_kw()
        } else {
            ScfKwargs::default()
        }
    }

    /// Every refused knob is refused with its reason, naming the entry
    /// point; the same knob is accepted by at least one sibling (otherwise
    /// it is not drift, and would not be listed).
    #[test]
    fn refused_knobs_are_refused_and_offered_by_a_sibling() {
        let set = |knob: ScfKnob, kw: &mut ScfKwargs<'static>| match knob {
            ScfKnob::Diis => kw.diis_flavor = Some(crate::diis::DiisFlavor::Adiis),
            ScfKnob::SmearingSigma => kw.smearing_sigma = Some(0.01),
            ScfKnob::Soscf => kw.soscf = Some(true),
            ScfKnob::Aurora => kw.aurora = Some(true),
            ScfKnob::TrahTrigger => kw.trah_trigger = Some(TrahTrigger::new(0.1).unwrap()),
            ScfKnob::StabilityDescent => kw.stability_descent = Some(true),
            ScfKnob::MomReference => kw.mom_reference = Some(crate::mom::MomReference::Previous),
            ScfKnob::Symmetry => kw.symmetry = true,
            ScfKnob::Functional => kw.functional = Some("PBE"),
            ScfKnob::DftGrid => {
                kw.dft_grid = Some(ferric_dft::grid::AtomicGridConfig::production())
            }
            ScfKnob::Dispersion => kw.dispersion = true,
            ScfKnob::DfGuess => kw.df_guess = true,
            ScfKnob::RshSrExchange => kw.rsh_sr_exchange = Some(crate::RshSrExchange::Link),
            ScfKnob::Screening => kw.screening = Some(crate::screening::ScreeningKind::Csb),
            ScfKnob::RshLrExchange => kw.rsh_lr_exchange = Some(crate::RshLrExchange::Cosx),
            ScfKnob::RshLrAnchor => kw.rsh_lr_anchor = Some(crate::RshLrAnchor::default()),
            ScfKnob::RshSrAce => kw.rsh_sr_ace = Some(3),
        };
        for entry in ALL {
            for &(knob, reason) in entry.refused() {
                let mut kw = base(entry);
                set(knob, &mut kw);
                let err = entry.options(kw).unwrap_err();
                assert_eq!(
                    err,
                    EntryOptionError::Refused {
                        entry,
                        knob,
                        reason
                    }
                );
                assert!(err.to_string().starts_with(entry.name()), "{err}");
                let offered = ALL.iter().any(|&sib| {
                    let mut kw = base(sib);
                    set(knob, &mut kw);
                    sib.options(kw).is_ok()
                });
                assert!(offered, "{knob:?} is refused everywhere");
            }
        }
    }

    /// Each knob is refused by some entry point (or it would not be a knob).
    #[test]
    fn every_knob_is_refused_somewhere() {
        for knob in ALL_SCF_KNOBS {
            assert!(
                ALL.iter()
                    .any(|e| e.refused().iter().any(|(k, _)| *k == knob)),
                "{knob:?}"
            );
        }
    }

    #[test]
    fn irrep_nelec_never_turns_symmetry_on() {
        let irrep = Some(vec![("A1".to_string(), 10)]);
        let kw = ScfKwargs {
            irrep_nelec: irrep.clone(),
            ..ScfKwargs::default()
        };
        assert_eq!(
            ScfEntryPoint::Dft.options(kw.clone()).unwrap_err(),
            EntryOptionError::IrrepNelecWithoutSymmetry(ScfEntryPoint::Dft)
        );
        let c = ScfEntryPoint::Rhf
            .options(kw)
            .unwrap()
            .into_rhf_config(crate::df_j::RiJTask::default())
            .unwrap();
        assert!(!c.symmetry);
        assert_eq!(c.irrep_nelec, irrep);
    }

    #[test]
    fn kohn_sham_needs_a_functional() {
        for entry in [ScfEntryPoint::Dft, ScfEntryPoint::Uks, ScfEntryPoint::Roks] {
            assert_eq!(
                entry.options(ScfKwargs::default()).unwrap_err(),
                EntryOptionError::MissingFunctional(entry)
            );
        }
    }

    /// Closed or open shell, Hartree-Fock or Kohn-Sham: omitted J and K are
    /// exact, and a builder next to a K fit is refused.
    #[test]
    fn omitted_jk_is_exact_at_every_entry_point() {
        let fit = |a: Option<&AuxBasis>| a.is_some_and(|a| a.fit().is_some());
        for entry in ALL {
            let o = entry.options(base(entry)).unwrap();
            assert!(!fit(o.df_j_aux.as_ref()) && !fit(o.df_k_aux.as_ref()));
            // Kohn-Sham says so: unset would be the solver's own fit.
            let off = entry.is_kohn_sham().then_some(AuxBasis::Off);
            assert_eq!((o.df_j_aux, o.df_k_aux), (off.clone(), off));
            let clash = ScfKwargs {
                k_builder: Some(KBuilderKind::Link),
                df_k_aux: Some(AuxBasis::default_jk()),
                ..base(entry)
            };
            assert!(matches!(
                entry.options(clash),
                Err(EntryOptionError::Contradiction { .. })
            ));
        }
        // rsh_sr_exchange = "link" keeps the long range on its fitter.
        let link_sr = ScfKwargs {
            rsh_sr_exchange: Some(crate::RshSrExchange::Link),
            ..ks_kw()
        };
        let o = ScfEntryPoint::Dft.options(link_sr).unwrap();
        assert_eq!((o.df_j_aux, o.df_k_aux), (Some(AuxBasis::Off), None));
    }
}
