//! The frozen core, `[ri]`, and `[local]` with the settings it resolves to.

use super::Config;
use ferric_core::mol::Molecule;
use serde::Deserialize;

impl Config {
    /// Every `frozen_core` key in the file, as `(section name, spec)`.
    ///
    /// `[gw] frozen_core` is reported only when it was actually written: unset
    /// means "follow `[rpa]`", and reporting it as a second, independent 0
    /// would put a key in the audit line that the user never typed.
    fn frozen_core_keys(&self) -> Vec<(&'static str, FrozenCore)> {
        let mut keys = vec![
            ("[mp2]", self.mp2.frozen_core),
            ("[rpa]", self.rpa.frozen_core),
        ];
        if let Some(fc) = self.gw.frozen_core {
            keys.push(("[gw]", fc));
        }
        keys
    }

    /// Reject a frozen core that would leave nothing to correlate, naming the
    /// section that set it.
    ///
    /// This is the same condition `ferric_core::orbitals::active_occ` enforces deep
    /// in the correlation kernels; catching it here turns "SCF converged, then
    /// a bare error 40 seconds later" into an error before any integral is
    /// computed, and lets the message name the TOML key (and whether the count
    /// came from `"auto"`) instead of just a number.
    ///
    /// The bound is the **minority-spin** occupied count, which is the binding
    /// one: freezing `n` orbitals freezes them in both spin channels, so an
    /// open-shell system runs out of β occupieds first. For a closed-shell
    /// molecule the two counts coincide.
    ///
    /// `frozen_core = 0` is always accepted (there is nothing to freeze, so
    /// nothing can be over-frozen) — including for a molecule with no
    /// electrons at all, which `n_frozen > 0` below would otherwise reject
    /// with a confusing message.
    ///
    /// Every section is checked, not just the one the selected `method.kind`
    /// consumes: a `frozen_core` that cannot be satisfied for this molecule is
    /// a broken input whichever method runs, and a `[mp2]` key that is wrong
    /// but silent today is a wrong number the day someone switches
    /// `method.kind` to an MP2 variant.
    ///
    /// Unlike the checks in [`load_config`](super::load_config), this one needs the molecule, and
    /// specifically the molecule after [`Molecule::apply_ecp`] — so it lives
    /// here and is called from the CLI once both are in hand.
    pub fn validate_frozen_core(&self, mol: &Molecule) -> Result<(), String> {
        // n_beta = (nelec - (multiplicity - 1)) / 2. Molecule construction has
        // already validated that this is a non-negative integer.
        let two_s = mol.multiplicity as i32 - 1;
        let n_occ_minority = ((mol.nelec() - two_s) / 2).max(0) as usize;
        for (section, spec) in self.frozen_core_keys() {
            let n_frozen = spec.resolve(mol);
            if n_frozen > 0 && n_frozen >= n_occ_minority {
                let source = if spec.is_auto() {
                    " (from frozen_core = \"auto\")"
                } else {
                    ""
                };
                return Err(format!(
                    "{section} frozen_core = {n_frozen}{source} freezes all {n_occ_minority} \
                     occupied orbital(s) of the minority spin — nothing left to correlate"
                ));
            }
        }
        Ok(())
    }

    /// One `[ferric] ...` line per `frozen_core = "auto"` key, reporting the
    /// number the convention picked.
    ///
    /// An auto count is a number the user did not write down, and it moves
    /// with the molecule and the basis (an ECP changes it). Printing it keeps a
    /// run's correlation space auditable from its log alone, the same way the
    /// memory budget's resolution is. Explicit counts print nothing — they are
    /// already in the input file.
    pub fn frozen_core_audit_lines(&self, mol: &Molecule) -> Vec<String> {
        self.frozen_core_keys()
            .into_iter()
            .filter(|(_, spec)| spec.is_auto())
            .map(|(section, spec)| {
                format!(
                    "frozen core: {} orbital(s) frozen from {section} frozen_core = \"auto\"",
                    spec.resolve(mol)
                )
            })
            .collect()
    }
}

/// The `frozen_core` key of a correlation section (`[mp2]`, `[rpa]`, `[gw]`):
/// either an explicit orbital count or `"auto"`.
///
/// ```toml
/// [mp2]
/// frozen_core = "auto"   # standard small-core count for THIS molecule
/// frozen_core = 3        # exactly three orbitals, whatever the molecule is
/// frozen_core = "none"   # correlate everything (the default, = 0)
/// ```
///
/// `true`/`false` are accepted as synonyms of `"auto"`/`"none"`, for anyone
/// coming from a program that spells the key `freeze_core = true`.
///
/// **Why a type rather than a `usize` the parser fills in.** `"auto"` cannot be
/// turned into a number without the molecule, which the parser does not have —
/// and the molecule is not final until the basis is loaded, because an ECP
/// changes the answer ([`Molecule::auto_frozen_core`]). Resolving on demand at
/// the use site, where `mol` is always in scope, means there is no window in
/// which a stale `0` can be read as "the user asked for no frozen core": an
/// unresolved value is not a number and does not compile into one.
///
/// Unknown spellings are a hard error, never a silent fall-through to 0 —
/// `frozen_core = "fc"` that quietly correlated the core would change published
/// energies with no diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrozenCore {
    /// `"auto"` (or `true`): freeze the standard small-core count for the
    /// molecule at hand, ECPs and ghost centers accounted for. See
    /// [`ferric_core::mol::core_orbitals`] for the convention and its
    /// deliberate exceptions (the 3d shell of Sc–Zn stays correlated).
    Auto,
    /// An explicit orbital count, exactly as written. `0` correlates
    /// everything.
    Count(usize),
}

impl Default for FrozenCore {
    /// `Count(0)`: correlate every occupied orbital.
    ///
    /// The default is deliberately NOT `Auto` — every published ferric number
    /// predating this key was computed all-electron, and flipping the default
    /// would silently change them. Frozen core is opt-in.
    fn default() -> Self {
        FrozenCore::Count(0)
    }
}

impl FrozenCore {
    /// Number of orbitals to freeze for `mol`.
    ///
    /// `mol` must be the calculation's molecule AFTER
    /// [`Molecule::apply_ecp`] — see that method for why an ECP changes the
    /// count.
    pub fn resolve(&self, mol: &Molecule) -> usize {
        match *self {
            FrozenCore::Auto => mol.auto_frozen_core(),
            FrozenCore::Count(n) => n,
        }
    }

    /// True when the count came from `"auto"` rather than the TOML naming a
    /// number. Only used to label the audit line the run prints — an auto
    /// count is a convention the user did not write down, so the run says
    /// which number it picked.
    pub fn is_auto(&self) -> bool {
        matches!(*self, FrozenCore::Auto)
    }
}

impl<'de> Deserialize<'de> for FrozenCore {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct FrozenCoreVisitor;

        impl serde::de::Visitor<'_> for FrozenCoreVisitor {
            type Value = FrozenCore;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a non-negative orbital count, \"auto\", or \"none\"")
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<FrozenCore, E> {
                usize::try_from(v)
                    .map(FrozenCore::Count)
                    .map_err(|_| E::custom(format!("frozen_core = {v} does not fit in a usize")))
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<FrozenCore, E> {
                usize::try_from(v).map(FrozenCore::Count).map_err(|_| {
                    E::custom(format!(
                        "frozen_core must be >= 0 (got {v}); use 0 or \"none\" to correlate \
                         every occupied orbital, or \"auto\" for the standard small core"
                    ))
                })
            }

            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<FrozenCore, E> {
                // `freeze_core = true` is how several other programs spell it;
                // accept it rather than make the user guess which word we want.
                Ok(if v {
                    FrozenCore::Auto
                } else {
                    FrozenCore::Count(0)
                })
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<FrozenCore, E> {
                match v.trim().to_ascii_lowercase().as_str() {
                    "auto" => Ok(FrozenCore::Auto),
                    "none" => Ok(FrozenCore::Count(0)),
                    other => Err(E::custom(format!(
                        "frozen_core: unknown value \"{other}\"; expected \"auto\" (standard \
                         small core for this molecule), \"none\", or a non-negative integer \
                         orbital count"
                    ))),
                }
            }
        }

        deserializer.deserialize_any(FrozenCoreVisitor)
    }
}

/// Optional `[ri]` section: the fitting metric of the RI (density-fitting)
/// factorization of the correlation step.
///
/// Absent, or `metric = "coulomb"`, is the Coulomb-metric fit every RI
/// method uses. `metric = "erfc"` is the omega-RI fit of Glasbrenner, Graf,
/// Ochsenfeld (JCTC 16, 6856 (2020)) and Luenser, Schurkus, Ochsenfeld (JCTC
/// 13, 1647 (2017)): erfc(omega r)/r three-index integrals with the
/// `V~^-1 V V~^-1` metric. It changes the energy (first order in the fit
/// error; ~1e-6 Eh for water at omega = 0.1) and buys nothing in this code:
/// the algebra stays dense. On `laplace-mp2` / `laplace-sos-mp2`
/// `metric = "erfc"` selects the omega-RI-CDD route (see `[mp2] cdd_*`).
#[derive(Deserialize, Default, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct RiCfg {
    /// `"coulomb"` (default) or `"erfc"`. Anything else is an error.
    pub metric: Option<String>,
    /// The attenuation omega in **Bohr⁻¹** (the papers' unit; their
    /// recommended value is 0.1). Required by `metric = "erfc"` (no
    /// default) and refused with `"coulomb"`. Must be finite and > 0.
    pub omega_bohr: Option<f64>,
}

impl RiCfg {
    /// The library fit this section names (strict).
    pub fn fit(&self) -> Result<ferric_mo::omega_ri::RiFit, String> {
        ferric_mo::omega_ri::RiFit::parse_config(self.metric.as_deref(), self.omega_bohr)
            .map_err(|e| format!("[ri] {e}"))
    }
}

/// `[local] scheme`: the local approximation applied to the method's
/// amplitudes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalScheme {
    /// No local approximation: the method is computed exactly (the default).
    None,
    /// Single-threshold amplitude truncation in the localized basis (WSHG23
    /// Eq. 8): pair amplitudes whose localized integral is at or below `eps`
    /// are dropped. `eps = 0` keeps every amplitude and reproduces the exact
    /// method.
    AmplitudeThreshold,
}

impl LocalScheme {
    /// The accepted spellings, in the order error messages list them.
    pub const SPELLINGS: &'static [&'static str] = &["none", "amplitude-threshold"];

    /// Strict parse; an unknown value is an error listing the accepted ones.
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        match s {
            "none" => Ok(LocalScheme::None),
            "amplitude-threshold" => Ok(LocalScheme::AmplitudeThreshold),
            other => Err(format!(
                "[local] scheme = {other:?} is not recognised; expected one of {}",
                Self::SPELLINGS
                    .iter()
                    .map(|v| format!("\"{v}\""))
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }

    /// The TOML spelling of the scheme (inverse of `parse_config_str`).
    pub fn as_str(self) -> &'static str {
        match self {
            LocalScheme::None => "none",
            LocalScheme::AmplitudeThreshold => "amplitude-threshold",
        }
    }
}

/// Optional `[local]` section: the local approximation of a correlated
/// method (`method.kind` = `rimp2`, `att-rimp2`, `drpa`, `linlccd` or
/// `opmp3`).
///
/// Absent (or `scheme = "none"`) means the method is computed EXACTLY. With
/// `scheme = "amplitude-threshold"` the threshold `eps` is part of the model
/// and has no default: it must be written, and every printout and run-log
/// record of the run carries it. See `Config::local_model` for the rules.
#[derive(Deserialize, Default, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct LocalCfg {
    /// `"none"` (default) or `"amplitude-threshold"`.
    pub scheme: Option<String>,
    /// The amplitude threshold ε (finite, >= 0). REQUIRED with
    /// `scheme = "amplitude-threshold"` (unless `eps_sweep` is given); an
    /// error with `scheme = "none"`. `0` keeps every amplitude.
    pub eps: Option<f64>,
    /// `kind = "drpa"` only: evaluate several ε in ONE job on one SCF and one
    /// ε-independent localized assembly. Sorted and de-duplicated; each value
    /// finite and >= 0. Mutually exclusive with `eps`.
    pub eps_sweep: Option<Vec<f64>>,
    /// Also compute the exact (canonical) reference and print the local
    /// error against it. Default false; an error with `scheme = "none"`.
    pub reference: Option<bool>,
    /// `kind = "rimp2"` only: the integral-direct local MP2, which never forms
    /// the global 3-index tensor. Default false.
    pub integral_direct: Option<bool>,
    /// Integral-direct only: aux fit-domain radius, Bohr. Default 10.0.
    pub aux_radius: Option<f64>,
    /// Integral-direct only: virtual domain radius on dipole centroids, Bohr.
    /// Default 20.0.
    pub virt_radius: Option<f64>,
    /// Integral-direct only: AO-support shell threshold on max |C|. Default
    /// 1e-4; 0 keeps every shell.
    pub ao_tail: Option<f64>,
    /// Integral-direct only: Cauchy–Schwarz triple cut on the batch integral
    /// stream. Default 1e-5.
    pub schwarz_skip: Option<f64>,
    /// Integral-direct only: nearest-atom batches merged per integral pass
    /// (>= 1). Only meaningful with `eri3_pass = "batches"` (default 4
    /// there); the default aux-major pass runs at 1 and rejects larger values.
    pub batch_merge: Option<usize>,
    /// Integral-direct only: stage-3 integral pass, `"aux-major"` (default)
    /// or `"batches"`.
    pub eri3_pass: Option<String>,
    /// Integral-direct only: R⁻⁶ pair-gate calibration constant (> 0, larger
    /// keeps more pairs), or `"off"`: every pair is kept. Omitted =
    /// `ferric_mp2::lmp2_direct::DIRECT_DEFAULT_PAIR_GATE_CAL`.
    pub gate_cal: Option<GateCalSpec>,
    /// Integral-direct only: ε-linked Schwarz virtual-candidate screen κ.
    /// Omitted = off. It bounds the plain Eq-8 mask only, so it needs
    /// `fock_screen = false` (an error otherwise).
    pub virt_schwarz_kappa: Option<f64>,
    /// Integral-direct only: the provable-empty pair skip (book
    /// §lmp2-direct-pair-skip), `"auto"` (default: on for an attenuated
    /// positive-definite kernel, off for Coulomb), `"on"`, `"off"` or
    /// `"audit"` (evaluate the bound on every pair, skip nothing, record
    /// the bound/actual ratios).
    pub pair_skip: Option<String>,
    /// Integral-direct only: make every integral the occupied gate reads. Default false: rows
    /// and columns whose estimated norm is a small part of ε count as zero (book
    /// §lmp2-gate-sketch).
    pub exact_gate: Option<bool>,
    /// Every local kind: the Fock-propagated screen of the amplitude mask (book
    /// §amplitude-lmp2-fock-screen), κ =
    /// `ferric_mp2::lmp2_amplitude::FOCK_SCREEN_KAPPA_DEFAULT`. Default true;
    /// `false` keeps the plain Eq-8 mask.
    pub fock_screen: Option<bool>,
    /// `kind = "rimp2"` / `"att-rimp2"` / `"opmp3"` only: which VV-HV virtual-space build
    /// to use, `"dense"` (default, O(N³)) or `"local"` (the opt-in
    /// threshold-sparse build, `ferric_mp2::vvhv_local`).
    pub virtual_space: Option<String>,
    /// `virtual_space = "local"` only: span-critical block threshold.
    /// Default 1e-9; 0 drops nothing.
    pub virtual_tau: Option<f64>,
    /// `virtual_space = "local"` only: basis-choice block threshold.
    /// Default 1e-6; 0 drops nothing.
    pub virtual_tau_loose: Option<f64>,
    /// `virtual_space = "local"` only: radius (Bohr) of the domain-local
    /// projected-minimal solves. Default 30.
    pub virtual_solve_radius: Option<f64>,
    /// `virtual_space = "local"` only: Boys pair-screen threshold. Default
    /// 1e-8; 0 rotates every pair.
    pub virtual_boys_tau: Option<f64>,
    /// Every local kind: λ (Bohr²/Ha²) of the λ-Boys
    /// occupied localization (finite, >= 0). Default
    /// [`ferric_mo::boys::LAMBDA_BOYS_DEFAULT`]; 0 = plain Boys.
    pub lambda_boys: Option<f64>,
    /// Every local kind: the occupied localization, one of
    /// [`ferric_mo::localize::OccupiedScheme::NAMES`]. Default `"boys"`;
    /// `lambda_boys` belongs to Boys and defaults to 0 with any other.
    pub localization: Option<String>,
    /// `kind = "rimp2"` / `"att-rimp2"` only: the stopping rule of the
    /// local-MP2 PCG
    /// (`ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config::cg_energy_target`):
    /// an energy target in Hartree (finite and > 0), or `"strict"` for the
    /// earlier relres 1e-6 / 1e-10 Ha rule, bit-identical. Omitted = the 1e-7
    /// Ha energy target
    /// (`ferric_mp2::lmp2_amplitude::LMP2_CG_ENERGY_TARGET_DEFAULT`).
    pub cg_energy_target: Option<CgEnergyTargetSpec>,
    /// `kind = "rimp2"` / `"att-rimp2"` in-core only: compute the Hylleraas
    /// mask certificate (`ferric_mp2::lmp2_mask_certificate`), an
    /// interval on the amplitude-mask error for the integrals solved.
    /// Default false; an error with `integral_direct = true`.
    pub mask_certificate: Option<bool>,
    /// `kind = "rs-mp2-rpa"` only: how the local approximation treats the
    /// long-range second-order term that is subtracted from the MP2 energy.
    /// `"per-range"` (default): every operator has its own amplitude mask, and
    /// the dRPA is masked too (`ferric_rpa::rs_mp2_rpa_local`, erf only).
    /// `"matched"`: both second-order terms on one kept set, the dRPA without a
    /// mask (`ferric_rpa::rs_mp2_rpa_matched`, erf and terf, formulation
    /// `"lr-rings"`).
    pub subtraction: Option<String>,
    /// Every local kind: integrals between `eps` and `eps / switch_ratio` are
    /// weighted smoothly between 0 and 1 (`ferric_mp2::cutoff`). Finite and
    /// >= 1; 1 is the sharp mask. Default
    /// `ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT`.
    pub switch_ratio: Option<f64>,
}

/// The `[local] cg_energy_target` key (and Python's `cg_energy_target=`): an
/// energy or a keyword, one key rather than two, the way `frozen_core` takes
/// a count or `"auto"`.
///
/// ```toml
/// [local]
/// cg_energy_target = 1e-8       # stop when the solver-error bound is under 1e-8 Ha
/// cg_energy_target = "strict"   # the relres 1e-6 / 1e-10 Ha rule
/// ```
///
/// Omitted means the 1e-7 Ha default. A non-positive or non-finite energy
/// and any other word are errors, never a silent fall-through to a default.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum CgEnergyTargetSpec {
    /// An energy target in Hartree.
    Ha(f64),
    /// A keyword; only `"strict"` is accepted.
    Keyword(String),
}

impl CgEnergyTargetSpec {
    /// The library stopping rule this spells, validated.
    pub fn resolve(&self) -> Result<ferric_mp2::lmp2_amplitude::CgEnergyTarget, String> {
        use ferric_mp2::lmp2_amplitude::CgEnergyTarget;
        match self {
            CgEnergyTargetSpec::Ha(t) => CgEnergyTarget::from_ha(*t),
            CgEnergyTargetSpec::Keyword(w) => CgEnergyTarget::from_keyword(w),
        }
        .map_err(|e| match e {
            ferric_core::error::FerricError::General(m) => m,
            e => e.to_string(),
        })
    }
}

/// The `[local] gate_cal` key (and Python's `gate_cal=`): the constant of the
/// pair gate, or the word `"off"`.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum GateCalSpec {
    /// The constant, > 0.
    Cal(f64),
    /// A keyword; only `"off"` is accepted.
    Keyword(String),
}

impl GateCalSpec {
    /// The constant; `None`: no gate.
    pub fn resolve(&self) -> Result<Option<f64>, String> {
        match self {
            GateCalSpec::Cal(x) if x.is_finite() && *x > 0.0 => Ok(Some(*x)),
            GateCalSpec::Keyword(w) if w == "off" => Ok(None),
            GateCalSpec::Cal(x) => Err(format!(
                "gate_cal must be finite and > 0, or \"off\" (got {x})"
            )),
            GateCalSpec::Keyword(w) => {
                Err(format!("gate_cal must be a number or \"off\" (got {w:?})"))
            }
        }
    }
}

/// The integral-direct locality knobs of a local MP2 run, with their
/// defaults applied (every one is a controlled approximation; the run prints
/// them). The defaults are `ferric_mp2::lmp2_direct::DirectConfig::production`.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalDirectKnobs {
    /// `[local] aux_radius`: radius (Bohr), > 0, of the auxiliary functions each
    /// occupied is fitted in; they fade out from there to 1.3 times it. Default 10.0.
    pub aux_radius: f64,
    /// `[local] virt_radius`: virtual domain radius on dipole centroids
    /// (Bohr), > 0, where the smooth cutoff starts. Default 20.0.
    pub virt_radius: f64,
    /// `[local] ao_tail`: threshold on the norm of an orbital's coefficients on
    /// one atom, >= 0.
    /// Default 1e-4.
    pub ao_tail: f64,
    /// `[local] schwarz_skip`: Cauchy–Schwarz triple cut on the batch
    /// integral stream, >= 0. Default 1e-5.
    pub schwarz_skip: f64,
    /// `[local] batch_merge`: nearest-atom batches merged per integral pass,
    /// >= 1 (1 under the aux-major pass, 4 by default under batches).
    pub batch_merge: usize,
    /// `[local] eri3_pass`: the stage-3 integral pass. Default aux-major.
    pub eri3_pass: ferric_mp2::lmp2_direct::Eri3Pass,
    /// `[local] gate_cal`: R⁻⁶ pair-gate calibration constant (> 0); `None`
    /// keeps every pair.
    pub gate_cal: Option<f64>,
    /// `[local] virt_schwarz_kappa`: ε-linked Schwarz virtual-candidate
    /// screen κ (> 0); `None` disables the screen.
    pub virt_schwarz_kappa: Option<f64>,
    /// `[local] pair_skip`: the provable-empty pair skip. Default auto.
    pub pair_skip: ferric_mp2::lmp2_direct::PairSkip,
    /// `[local] exact_gate`: make every integral the occupied gate reads. Default false.
    pub exact_gate: bool,
}

/// `virt_schwarz_kappa` bounds the bare integrals (the plain Eq-8 mask) and
/// can drop virtuals the Fock screen keeps, so the two are refused together
/// (book §amplitude-lmp2-fock-screen-candidates).
fn refuse_kappa_under_fock_screen(
    fock_on: bool,
    direct: Option<&LocalDirectKnobs>,
) -> Result<(), String> {
    if fock_on && direct.is_some_and(|d| d.virt_schwarz_kappa.is_some()) {
        return Err(
            "[local] virt_schwarz_kappa bounds the bare integrals (the plain Eq-8 \
                    mask) and can drop virtuals the Fock screen keeps; set \
                    fock_screen = false to use it"
                .to_string(),
        );
    }
    Ok(())
}

/// A resolved `scheme = "amplitude-threshold"` model. An exact run has none
/// (`Config::local_model` returns `Ok(None)`).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalModel {
    /// The ε points: one for `eps`, the sorted de-duplicated sweep for
    /// `eps_sweep`.
    pub eps: Vec<f64>,
    /// `[local] switch_ratio`: the width of the smooth cutoff, default
    /// applied.
    pub switch_ratio: f64,
    /// Whether the points came from `eps_sweep`.
    pub is_sweep: bool,
    /// `[local] reference`.
    pub reference: bool,
    /// `Some` exactly when `integral_direct = true`.
    pub direct: Option<LocalDirectKnobs>,
    /// `[local] virtual_space` with its thresholds (default dense).
    pub virtual_space: ferric_mp2::vvhv_local::VirtualSpace,
    /// `[local] lambda_boys`, default applied. Every local kind reads it.
    pub lambda_boys: f64,
    /// `[local] localization`, default applied. Every local kind reads it.
    pub localization: ferric_mo::localize::OccupiedScheme,
    /// `[local] fock_screen`: the Fock-propagated mask screen's κ, on both
    /// the in-core and the integral-direct path. `Some(
    /// ferric_mp2::lmp2_amplitude::FOCK_SCREEN_KAPPA_DEFAULT)` by default,
    /// `None` with `fock_screen = false`. Every local kind reads it.
    pub fock_screen: Option<f64>,
    /// `[local] cg_energy_target`, resolved: the 1e-7 Ha energy target when
    /// omitted (local MP2 only; the other kinds refuse the key).
    pub cg_energy_target: ferric_mp2::lmp2_amplitude::CgEnergyTarget,
    /// `[local] mask_certificate`: compute the Hylleraas mask certificate
    /// (in-core local MP2 only). Default false.
    pub mask_certificate: bool,
    /// `Some` exactly when `subtraction = "matched"` (rs-mp2-rpa).
    pub matched: Option<ferric_rpa::rs_mp2_rpa_matched::MatchedLocal>,
}

impl LocalModel {
    /// The tightest ε of the run, whose local run is the largest.
    pub(crate) fn smallest_eps(&self) -> f64 {
        self.eps.iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// The settings beside ε that define the energy, as results record them.
    pub fn maps(&self) -> ferric_mp2::certificate::LocalMaps {
        ferric_mp2::certificate::LocalMaps {
            switch_ratio: self.switch_ratio,
            fock_screen: self.fock_screen,
            lambda_boys: self.lambda_boys,
        }
    }

    /// The amplitude-pattern config shared by the local MP2 and local OP-MP3
    /// runs (CLI and Python): the first ε, the frozen core, the 3-index
    /// budget, and the maps (`fock_screen`, `lambda_boys`, `virtual_space`)
    /// with their production defaults; every other field at the library
    /// default.
    pub fn amplitude_config(
        &self,
        frozen_core: usize,
        eri3_budget_bytes: Option<usize>,
    ) -> ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config {
        ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config {
            switch_ratio: self.switch_ratio,
            fock_screen: self.fock_screen,
            virtual_space: self.virtual_space.clone(),
            lambda_boys: self.lambda_boys,
            localization: self.localization,
            cg_energy_target: self.cg_energy_target,
            ..ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config::production(
                self.eps[0],
                frozen_core,
                eri3_budget_bytes,
            )
        }
    }

    /// The library configs of a local RI-MP2 run (`kind = "rimp2"` /
    /// `"att-rimp2"` with `scheme = "amplitude-threshold"`, Python
    /// `run_rimp2(local=...)`): the amplitude config at the first ε, and the
    /// integral-direct maps when `integral_direct = true`. The CLI and the
    /// Python binding both build their configs HERE, so a default cannot
    /// drift between the two entry points
    /// (`local_rimp2_configs_are_the_production_defaults` pins them).
    pub fn rimp2_configs(
        &self,
        frozen_core: usize,
        eri3_budget_bytes: Option<usize>,
    ) -> (
        ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config,
        Option<ferric_mp2::lmp2_direct::DirectConfig>,
    ) {
        let lcfg = ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config {
            compute_reference: self.reference,
            mask_certificate: self.mask_certificate,
            pair_gate_cal: self.direct.as_ref().and_then(|d| d.gate_cal),
            ..self.amplitude_config(frozen_core, eri3_budget_bytes)
        };
        let dcfg = self
            .direct
            .as_ref()
            .map(|d| ferric_mp2::lmp2_direct::DirectConfig {
                aux_radius_bohr: d.aux_radius,
                virt_radius_bohr: Some(d.virt_radius),
                ao_tail: d.ao_tail,
                schwarz_skip: d.schwarz_skip,
                batch_merge: d.batch_merge,
                eri3_pass: d.eri3_pass,
                virt_schwarz_kappa: d.virt_schwarz_kappa,
                pair_skip: d.pair_skip,
                exact_gate: d.exact_gate,
                ..ferric_mp2::lmp2_direct::DirectConfig::production()
            });
        (lcfg, dcfg)
    }
}

impl LocalCfg {
    /// The integral-direct locality maps: `None` unless `integral_direct = true`
    /// (and an error if a map key is set without it).
    fn direct_knobs(&self) -> Result<Option<LocalDirectKnobs>, String> {
        if self.integral_direct == Some(true) {
            let pos = |k: &str, v: Option<f64>, d: f64| -> Result<f64, String> {
                let x = v.unwrap_or(d);
                if x.is_finite() && x > 0.0 {
                    Ok(x)
                } else {
                    Err(format!("[local] {k} must be finite and > 0 (got {x})"))
                }
            };
            let nonneg = |k: &str, v: Option<f64>, d: f64| -> Result<f64, String> {
                let x = v.unwrap_or(d);
                if x.is_finite() && x >= 0.0 {
                    Ok(x)
                } else {
                    Err(format!("[local] {k} must be finite and >= 0 (got {x})"))
                }
            };
            let opt_pos = |k: &str, v: Option<f64>| -> Result<Option<f64>, String> {
                match v {
                    Some(x) if !(x.is_finite() && x > 0.0) => {
                        Err(format!("[local] {k} must be finite and > 0 (got {x})"))
                    }
                    other => Ok(other),
                }
            };
            let (eri3_pass, batch_merge) = ferric_mp2::lmp2_direct::DirectConfig::resolve_pass(
                self.eri3_pass.as_deref(),
                self.batch_merge,
            )
            .map_err(|e| format!("[local] {e}"))?;
            // The defaults have one home, shared with every other entry
            // point: `ferric_mp2::lmp2_direct::DirectConfig::production`.
            let prod = ferric_mp2::lmp2_direct::DirectConfig::production();
            Ok(Some(LocalDirectKnobs {
                aux_radius: pos("aux_radius", self.aux_radius, prod.aux_radius_bohr)?,
                virt_radius: pos(
                    "virt_radius",
                    self.virt_radius,
                    prod.virt_radius_bohr
                        .expect("production maps carry a virtual radius"),
                )?,
                ao_tail: nonneg("ao_tail", self.ao_tail, prod.ao_tail)?,
                schwarz_skip: nonneg("schwarz_skip", self.schwarz_skip, prod.schwarz_skip)?,
                batch_merge,
                eri3_pass,
                gate_cal: match &self.gate_cal {
                    None => Some(ferric_mp2::lmp2_direct::DIRECT_DEFAULT_PAIR_GATE_CAL),
                    Some(cal) => cal.resolve().map_err(|e| format!("[local] {e}"))?,
                },
                virt_schwarz_kappa: opt_pos("virt_schwarz_kappa", self.virt_schwarz_kappa)?,
                pair_skip: match self.pair_skip.as_deref() {
                    None => prod.pair_skip,
                    Some(v) => ferric_mp2::lmp2_direct::PairSkip::parse_config_str(v)
                        .map_err(|e| format!("[local] pair_skip: {e}"))?,
                },
                exact_gate: self.exact_gate.unwrap_or(prod.exact_gate),
            }))
        } else {
            if self.sets_direct_knobs() {
                return Err(
                    "[local] aux_radius / virt_radius / ao_tail / schwarz_skip / \
                        batch_merge / eri3_pass / gate_cal / virt_schwarz_kappa / pair_skip / \
                        exact_gate are the integral-direct \
                        locality maps and are read only with integral_direct = true; \
                        without it they would be silently ignored"
                        .to_string(),
                );
            }
            Ok(None)
        }
    }

    /// `[local] localization` with `lambda_boys` and `fock_screen`, defaults
    /// applied. `lambda_boys` is a Boys setting: with another scheme it
    /// defaults to 0 and any other value is refused.
    fn occupied_settings(
        &self,
        eps: f64,
    ) -> Result<(ferric_mo::localize::OccupiedScheme, f64, Option<f64>), String> {
        use ferric_mo::localize::OccupiedScheme;
        let localization = self
            .localization
            .as_deref()
            .map_or(Ok(Default::default()), |s| {
                OccupiedScheme::parse(s).map_err(|e| format!("[local] {e}"))
            })?;
        let (lambda_boys, fock_screen) = self.model_defaults(eps);
        if localization == OccupiedScheme::Boys {
            return Ok((localization, lambda_boys, fock_screen));
        }
        match self.lambda_boys.unwrap_or(0.0) {
            0.0 => Ok((localization, 0.0, fock_screen)),
            lambda => Err(format!(
                "[local] lambda_boys = {lambda} belongs to localization = \"boys\"; remove it \
                 for {:?}",
                localization.name()
            )),
        }
    }

    /// `(lambda_boys, fock_screen)` with every key the user left out taken
    /// from the library's production model
    /// (`AmplitudeLmp2Config::production`, the single source of the
    /// defaults). `fock_screen = true` asks for the production κ.
    fn model_defaults(&self, eps: f64) -> (f64, Option<f64>) {
        use ferric_mp2::lmp2_amplitude::{AmplitudeLmp2Config, FOCK_SCREEN_KAPPA_DEFAULT};
        let prod = AmplitudeLmp2Config::production(eps, 0, None);
        let fock_screen = match self.fock_screen {
            None => prod.fock_screen,
            Some(true) => prod.fock_screen.or(Some(FOCK_SCREEN_KAPPA_DEFAULT)),
            Some(false) => None,
        };
        (self.lambda_boys.unwrap_or(prod.lambda_boys), fock_screen)
    }

    fn sets_direct_knobs(&self) -> bool {
        self.aux_radius.is_some()
            || self.virt_radius.is_some()
            || self.ao_tail.is_some()
            || self.schwarz_skip.is_some()
            || self.batch_merge.is_some()
            || self.eri3_pass.is_some()
            || self.gate_cal.is_some()
            || self.virt_schwarz_kappa.is_some()
            || self.pair_skip.is_some()
            || self.exact_gate.is_some()
    }

    fn sets_virtual_thresholds(&self) -> bool {
        self.virtual_tau.is_some()
            || self.virtual_tau_loose.is_some()
            || self.virtual_solve_radius.is_some()
            || self.virtual_boys_tau.is_some()
    }

    /// `[local] virtual_space` and its thresholds, strict: an unknown
    /// selector, a bad value, or a threshold without `virtual_space =
    /// "local"` (which would silently ignore it) is an error.
    fn virtual_space(&self) -> Result<ferric_mp2::vvhv_local::VirtualSpace, String> {
        use ferric_mp2::vvhv_local::{LocalVvhvConfig, VirtualSpace};
        let d = LocalVvhvConfig::default();
        let nonneg = |k: &str, v: Option<f64>, dflt: f64| -> Result<f64, String> {
            let x = v.unwrap_or(dflt);
            if x.is_finite() && x >= 0.0 {
                Ok(x)
            } else {
                Err(format!("[local] {k} must be finite and >= 0 (got {x})"))
            }
        };
        let radius = match self.virtual_solve_radius {
            None => d.solve_radius_bohr,
            Some(r) if r.is_finite() && r > 0.0 => Some(r),
            Some(r) => {
                return Err(format!(
                    "[local] virtual_solve_radius must be finite and > 0 (got {r})"
                ))
            }
        };
        let lc = LocalVvhvConfig {
            tau: nonneg("virtual_tau", self.virtual_tau, d.tau)?,
            tau_loose: nonneg("virtual_tau_loose", self.virtual_tau_loose, d.tau_loose)?,
            solve_radius_bohr: radius,
            boys_tau: nonneg("virtual_boys_tau", self.virtual_boys_tau, d.boys_tau)?,
            ..d
        };
        let vs = match self.virtual_space.as_deref() {
            None => VirtualSpace::Dense,
            Some(s) => VirtualSpace::parse_config_str(s, lc).map_err(|e| format!("[local] {e}"))?,
        };
        if vs == VirtualSpace::Dense && self.sets_virtual_thresholds() {
            return Err(
                "[local] virtual_tau / virtual_tau_loose / virtual_solve_radius / \
                 virtual_boys_tau are the thresholds of the local VV-HV build and are read \
                 only with virtual_space = \"local\"; with the dense build they would be \
                 silently ignored"
                    .to_string(),
            );
        }
        Ok(vs)
    }

    /// The kind-independent rules of `[local]`: values, and which keys go
    /// with which scheme. `Ok(None)` is an exact run.
    pub fn model(&self) -> Result<Option<LocalModel>, String> {
        let scheme = match self.scheme.as_deref() {
            None => LocalScheme::None,
            Some(s) => LocalScheme::parse_config_str(s)?,
        };
        if scheme == LocalScheme::None {
            let stray: Vec<&str> = [
                ("eps", self.eps.is_some()),
                ("eps_sweep", self.eps_sweep.is_some()),
                ("switch_ratio", self.switch_ratio.is_some()),
                ("reference", self.reference.is_some()),
                ("integral_direct", self.integral_direct.is_some()),
                ("aux_radius", self.aux_radius.is_some()),
                ("virt_radius", self.virt_radius.is_some()),
                ("ao_tail", self.ao_tail.is_some()),
                ("schwarz_skip", self.schwarz_skip.is_some()),
                ("batch_merge", self.batch_merge.is_some()),
                ("eri3_pass", self.eri3_pass.is_some()),
                ("gate_cal", self.gate_cal.is_some()),
                ("virt_schwarz_kappa", self.virt_schwarz_kappa.is_some()),
                ("pair_skip", self.pair_skip.is_some()),
                ("exact_gate", self.exact_gate.is_some()),
                ("fock_screen", self.fock_screen.is_some()),
                ("virtual_space", self.virtual_space.is_some()),
                ("virtual_tau", self.virtual_tau.is_some()),
                ("virtual_tau_loose", self.virtual_tau_loose.is_some()),
                ("virtual_solve_radius", self.virtual_solve_radius.is_some()),
                ("virtual_boys_tau", self.virtual_boys_tau.is_some()),
                ("lambda_boys", self.lambda_boys.is_some()),
                ("localization", self.localization.is_some()),
                ("cg_energy_target", self.cg_energy_target.is_some()),
                ("mask_certificate", self.mask_certificate.is_some()),
                ("subtraction", self.subtraction.is_some()),
            ]
            .into_iter()
            .filter_map(|(k, set)| set.then_some(k))
            .collect();
            if !stray.is_empty() {
                return Err(format!(
                    "[local] {} set with scheme = \"none\" (the exact method), which would \
                     silently ignore {}; set scheme = \"amplitude-threshold\" to run the local \
                     approximation, or remove {}",
                    stray.join(", "),
                    one_or_many(stray.len(), "it", "them"),
                    one_or_many(stray.len(), "the key", "the keys"),
                ));
            }
            return Ok(None);
        }
        let check_eps = |what: &str, e: f64| {
            ferric_mp2::lmp2_amplitude::check_eps(&format!("[local] {what}"), e)
        };
        let (eps, is_sweep) = match (self.eps, &self.eps_sweep) {
            (Some(_), Some(_)) => {
                return Err(
                    "[local] eps and eps_sweep are mutually exclusive: give one \
                            threshold (eps) or a list of them (eps_sweep), not both"
                        .to_string(),
                )
            }
            (None, None) => {
                return Err(
                    "[local] scheme = \"amplitude-threshold\" requires eps (or, for \
                            kind = \"drpa\", eps_sweep): the threshold is part of the model \
                            and has no default. eps = 0 keeps every amplitude (the exact \
                            method). The error grows with the molecule: run two values, \
                            such as 1e-5 and 1e-6, and compare the energies."
                        .to_string(),
                )
            }
            (Some(e), None) => {
                check_eps("eps", e)?;
                (vec![e], false)
            }
            (None, Some(v)) => {
                let mut s = v.clone();
                // NaN-tolerant sort, so a `nan` literal reaches the
                // finiteness check (the lesson `r0_sweep` learned).
                s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                s.dedup();
                if s.is_empty() {
                    return Err("[local] eps_sweep is empty".to_string());
                }
                for &e in &s {
                    check_eps("eps_sweep values", e)?;
                }
                (s, true)
            }
        };
        let direct = self.direct_knobs()?;
        let virtual_space = self.virtual_space()?;
        let (localization, lambda_boys, fock_screen) = self.occupied_settings(eps[0])?;
        ferric_mo::boys::check_lambda_boys(lambda_boys).map_err(|e| format!("[local] {e}"))?;
        let fock_on = fock_screen.is_some();
        refuse_kappa_under_fock_screen(fock_on, direct.as_ref())?;
        let cg_energy_target = self
            .cg_energy_target
            .as_ref()
            .map_or(Ok(Default::default()), CgEnergyTargetSpec::resolve)
            .map_err(|e| format!("[local] {e}"))?;
        let mask_certificate = mask_certificate_in_core(self.mask_certificate, direct.as_ref())?;
        let switch_ratio = self
            .switch_ratio
            .unwrap_or(ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT);
        ferric_mp2::cutoff::check_switch_ratio("[local] switch_ratio", switch_ratio)?;
        let matched = self.matched(eps[0], switch_ratio, (localization, lambda_boys))?;
        Ok(Some(LocalModel {
            eps,
            switch_ratio,
            is_sweep,
            reference: self.reference.unwrap_or(false),
            direct,
            virtual_space,
            lambda_boys,
            localization,
            fock_screen,
            cg_energy_target,
            mask_certificate,
            matched,
        }))
    }

    /// `subtraction` at the resolved settings: `Some` for the matched
    /// subtraction. Keys the matched solve does not read are errors.
    fn matched(
        &self,
        eps: f64,
        switch_ratio: f64,
        (localization, lambda_boys): (ferric_mo::localize::OccupiedScheme, f64),
    ) -> Result<Option<ferric_rpa::rs_mp2_rpa_matched::MatchedLocal>, String> {
        match self.subtraction.as_deref() {
            None | Some("per-range") => Ok(None),
            Some("matched") if self.cg_energy_target.is_some() => Err(
                "[local] cg_energy_target is not read with subtraction = \"matched\", whose \
                 pair solves stop at a fixed relative residual; remove it"
                    .to_string(),
            ),
            Some("matched") if self.fock_screen == Some(true) => Err(
                "[local] fock_screen = true is not read with subtraction = \"matched\", whose \
                 mask reads the bare Coulomb integrals; remove it"
                    .to_string(),
            ),
            Some("matched") => {
                let m = ferric_rpa::rs_mp2_rpa_matched::MatchedLocal {
                    eps,
                    switch_ratio,
                    lambda_boys,
                    localization,
                };
                m.validate().map_err(|e| format!("[local] {e}"))?;
                Ok(Some(m))
            }
            Some(other) => Err(format!(
                "[local] unknown subtraction \"{other}\"; expected \"per-range\" or \"matched\""
            )),
        }
    }
}

/// `one` for a count of 1, else `many` (error-message grammar).
fn one_or_many(n: usize, one: &'static str, many: &'static str) -> &'static str {
    if n == 1 {
        one
    } else {
        many
    }
}

/// `[local] mask_certificate` (default false), refused with
/// `integral_direct = true`: the certificate needs the global 3-index tensor
/// that path never forms, and it does not bound the error of its maps.
fn mask_certificate_in_core(
    requested: Option<bool>,
    direct: Option<&LocalDirectKnobs>,
) -> Result<bool, String> {
    let on = requested.unwrap_or(false);
    if on && direct.is_some() {
        return Err(
            "[local] mask_certificate is available on the in-core local MP2 only: it \
             needs the global 3-index tensor that integral_direct = true never forms, and \
             it would not bound the error of the integral-direct locality maps"
                .to_string(),
        );
    }
    Ok(on)
}
