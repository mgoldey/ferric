//! How a correlated method's reference SCF builds J and K.
//!
//! One named switch, `scf_jk`, shared by every MP2-family entry point (Python
//! and the CLI), so that "RI-JK reference" means the same
//! [`RhfConfig`] fields everywhere:
//!
//! | `scf_jk`    | J                      | K                      |
//! |-------------|------------------------|------------------------|
//! | `"exact"`   | four-centre            | four-centre (`k_builder` direct/link/cosx) |
//! | `"rijk"`    | RI-J on `jk_aux`       | RI-K on `jk_aux`       |
//! | `"rijcosx"` | RI-J on `jk_aux`       | COSX (seminumerical)   |
//!
//! `jk_aux` defaults to the JK-fit set matched to the orbital basis
//! ([`matched_jk_aux`]); what an omitted
//! `scf_jk` means is [`defaults`].
//! It is the SCF's JK-fitting basis and is deliberately a different knob from
//! the correlation method's RI auxiliary basis: an MP2-fit basis used for K
//! costs mHa-scale error.
//!
//! The parser is strict (config-honesty convention): an unknown mode, a
//! `jk_aux` that would be ignored (with `"exact"`) or that names no basis
//! (an opt-out spelling), and a `k_builder` that the mode would silently
//! override are all errors, never a quiet pick.

pub mod defaults;

use crate::options::{AuxBasis, KBuilderKind};
use crate::rhf::RhfConfig;
use defaults::OmittedJk;

/// The JK-fitting basis of an orbital basis with no matched set of its own:
/// the same one the SCF layer auto-applies for a functional.
pub const DEFAULT_SCF_JK_AUX: &str = crate::fock_assembly::DEFAULT_JK_AUX;

/// The JK-fitting basis Weigend fitted for the orbital basis `orbital`
/// (case-insensitive bundled name): `cc-pvtz-jkfit` for cc-pVDZ and cc-pVTZ
/// (no cc-pVDZ-JKFIT set exists; the TZ set is the DZ partner),
/// `cc-pvqz-jkfit` for cc-pVQZ, `aug-cc-pv{d,t,q}z-jkfit` for the augmented
/// sets, and [`DEFAULT_SCF_JK_AUX`] for every other orbital basis.
pub fn matched_jk_aux(orbital: &str) -> &'static str {
    match orbital.trim().to_ascii_lowercase().as_str() {
        "cc-pvdz" | "cc-pvtz" => "cc-pvtz-jkfit",
        "cc-pvqz" => "cc-pvqz-jkfit",
        "aug-cc-pvdz" => "aug-cc-pvdz-jkfit",
        "aug-cc-pvtz" => "aug-cc-pvtz-jkfit",
        "aug-cc-pvqz" => "aug-cc-pvqz-jkfit",
        _ => DEFAULT_SCF_JK_AUX,
    }
}

/// The accepted `scf_jk` spellings, in the order error messages list them.
pub const SCF_JK_MODES: &[&str] = &["exact", "rijk", "rijcosx"];

/// How the reference SCF builds J and K.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScfJkMode {
    /// Four-centre J and K (exchange from `k_builder`).
    Exact,
    /// RI-J + RI-K on one JK-fitting basis.
    RiJk,
    /// RI-J + COSX exchange (the RIJCOSX composite).
    RiJCosx,
}

impl ScfJkMode {
    /// Strict parse of an `scf_jk` value: exactly `"exact"`, `"rijk"` or
    /// `"rijcosx"`. Anything else is an error naming the accepted values.
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        match s {
            "exact" => Ok(Self::Exact),
            "rijk" => Ok(Self::RiJk),
            "rijcosx" => Ok(Self::RiJCosx),
            other => Err(format!(
                "unknown value \"{other}\"; expected one of {SCF_JK_MODES:?}"
            )),
        }
    }

    /// The canonical spelling, as echoed on results.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::RiJk => "rijk",
            Self::RiJCosx => "rijcosx",
        }
    }
}

/// The names a surface gives the three knobs, so errors quote what the
/// user actually typed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScfJkKeys {
    /// Key that selects the [`ScfJkMode`].
    pub mode: &'static str,
    /// Key that names the JK-fitting basis.
    pub aux: &'static str,
    /// Key that selects the exchange builder for an exact reference.
    pub k_builder: &'static str,
}

impl ScfJkKeys {
    /// The Python MP2 entry points' kwargs.
    pub const PYTHON: Self = Self {
        mode: "scf_jk",
        aux: "jk_auxbasis",
        k_builder: "k_builder",
    };
    /// The CLI `[scf]` keys.
    pub const CLI: Self = Self {
        mode: "[scf] jk",
        aux: "[scf] jk_aux",
        k_builder: "[scf] k_builder",
    };
}

/// Why orbital-optimised MP2 refuses an RIJCOSX reference. Shared by the
/// Python `run_oo_rimp2` / `run_optimize(method="oo-rimp2")` and the CLI
/// `oo-rimp2` kind.
pub const OO_BUILDS_EXACT_OR_RIJK: &str = "orbital-optimised MP2 rebuilds J/K at every \
     orbital step on the reference's own route, which must be four-centre or RI-JK (RI-J and \
     RI-K on one JK-fitting basis); COSX exchange has no OO route, so an RIJCOSX reference \
     would change only the starting orbitals while the result claimed it";

/// The SCF settings a correlated gradient driver solves its reference with at
/// every geometry: the caller's config, or by default
/// [`RhfConfig::gradient_reference`]. Carried by [`ScfJk`] (the RI-MP2-family
/// gradients) and `ferric_rpa::gradient::RpaGradientRoute`.
#[derive(Debug, Clone, Default)]
pub struct ReferenceScf(Option<std::sync::Arc<RhfConfig>>);

/// Equal when both are the default or both are clones of one value.
impl PartialEq for ReferenceScf {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (None, None) => true,
            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl ReferenceScf {
    /// The settings of `config`, used as given except `check_stability` (a
    /// diagnostic of one final SCF, not of every geometry's; lower them with
    /// [`ScfOptions::for_gradient_reference`](crate::options::ScfOptions::for_gradient_reference)
    /// to keep the tight default `density_conv`).
    ///
    /// # Errors
    ///
    /// A setting whose energy the correlated gradients do not differentiate
    /// ([`refuse_unsupported_correlated_reference`](crate::gradient::refuse_unsupported_correlated_reference)).
    pub fn new(config: &RhfConfig) -> Result<Self, ferric_core::error::FerricError> {
        crate::gradient::refuse_unsupported_correlated_reference(config)?;
        let mut config = config.clone();
        config.check_stability = false;
        Ok(Self(Some(std::sync::Arc::new(config))))
    }

    /// The warning for an explicit `density_conv` (spelled `key` by the
    /// frontend) looser than the default of a gradient's reference SCF.
    pub fn loose_density_conv_warning(key: &str, density_conv: f64) -> Option<String> {
        let tight = RhfConfig::GRADIENT_REFERENCE_DENSITY_CONV;
        (density_conv > tight).then(|| {
            format!(
                "{key} = {density_conv:e} is looser than the default {tight:e} of this gradient, \
                 which assumes a converged reference SCF: the forces lose accuracy"
            )
        })
    }

    /// The reference SCF's config in the external potential `ext`, which
    /// replaces the one of the caller's config: the driver differentiates
    /// `ext`.
    pub fn config(
        &self,
        ext: Option<&ferric_core::external_potential::ExternalPotential>,
    ) -> RhfConfig {
        match &self.0 {
            None => RhfConfig::gradient_reference(ext.cloned()),
            Some(c) => RhfConfig {
                external_potential: ext.cloned(),
                ..(**c).clone()
            },
        }
    }
}

/// A resolved `scf_jk` choice: the mode plus the JK-fitting basis it uses
/// (`None` exactly when the mode is [`ScfJkMode::Exact`]), and the J/K
/// digest of the direct four-centre builds.
///
/// The correlated gradient drivers re-solve their reference SCF at each
/// geometry from this choice alone, so it also carries the reference's
/// `jk_digest` ([`RhfConfig::jk_digest`], CLI `[scf] jk_digest`): those
/// drivers write it into the reference's config, whose SCF records it on
/// its Schwarz bounds (which the closed-shell response reuses). Build one with
/// [`ScfJk::exact`], [`ScfJk::rijk`] or [`ScfJk::resolve`] (each leaves the
/// digest unset) and [`ScfJk::with_jk_digest`]; the same holds for the
/// reference's `gc_kernel` ([`ScfJk::with_gc_kernel`]). Every other setting of
/// that SCF is [`ScfJk::reference`] ([`ScfJk::with_reference`]).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ScfJk {
    /// How J and K are built.
    pub mode: ScfJkMode,
    /// JK-fitting basis; `None` exactly when `mode` is
    /// [`ScfJkMode::Exact`].
    pub aux: Option<crate::FitBasis>,
    /// The digest of the reference's direct four-centre J/K builds
    /// ([`RhfConfig::jk_digest`]): `None` leaves the reference config's own
    /// value (unset: `FERRIC_JK_DIGEST`, then `pair`). Read only by the drivers that build their reference
    /// from this choice (the RI-MP2-family gradients); [`Self::apply`]
    /// leaves the config's own value alone.
    pub jk_digest: Option<crate::quartet_scatter::JkDigest>,
    /// The shared-primitive kernel of the reference's rotated direct J/K
    /// walk ([`RhfConfig::gc_kernel`]), carried like `jk_digest`: `None`
    /// leaves the reference config's own value (unset: `FERRIC_GC_KERNEL`,
    /// then `off`).
    pub gc_kernel: Option<crate::direct_jk::GcKernel>,
    /// The settings of the reference SCF the gradient drivers solve at each
    /// geometry (convergence, guess, screening, ...).
    pub reference: ReferenceScf,
}

impl ScfJk {
    /// The four-centre reference (`"exact"`), digest unset.
    pub fn exact() -> Self {
        Self {
            mode: ScfJkMode::Exact,
            aux: None,
            jk_digest: None,
            gc_kernel: None,
            reference: ReferenceScf::default(),
        }
    }

    /// RI-J + RI-K on the JK-fitting basis `aux` (`"rijk"`), digest unset.
    pub fn rijk(aux: crate::FitBasis) -> Self {
        Self {
            mode: ScfJkMode::RiJk,
            aux: Some(aux),
            jk_digest: None,
            gc_kernel: None,
            reference: ReferenceScf::default(),
        }
    }

    /// This choice with the reference's J/K digest `digest` (`None`:
    /// `FERRIC_JK_DIGEST`, then `pair`).
    pub fn with_jk_digest(mut self, digest: Option<crate::quartet_scatter::JkDigest>) -> Self {
        self.jk_digest = digest;
        self
    }

    /// This choice with the reference's shared-primitive kernel setting
    /// `kernel` (`None`: `FERRIC_GC_KERNEL`, then `auto`).
    pub fn with_gc_kernel(mut self, kernel: Option<crate::direct_jk::GcKernel>) -> Self {
        self.gc_kernel = kernel;
        self
    }

    /// This choice with the reference SCF of the gradient drivers solved on
    /// `config`, its `jk_digest` and `gc_kernel` included. The J/K route
    /// stays this choice's.
    ///
    /// # Errors
    ///
    /// Those of [`ReferenceScf::new`].
    pub fn with_reference(
        mut self,
        config: &RhfConfig,
    ) -> Result<Self, ferric_core::error::FerricError> {
        self.reference = ReferenceScf::new(config)?;
        self.jk_digest = config.jk_digest;
        self.gc_kernel = config.gc_kernel;
        Ok(self)
    }

    /// `base` as the config of a gradient driver's reference SCF: a geometry
    /// task ([`RhfConfig::for_geometry_task`]) on this J/K route, with the
    /// digest and kernel this choice names (unset keeps `base`'s).
    pub fn on_route(&self, base: &RhfConfig) -> RhfConfig {
        let mut cfg = base.for_geometry_task();
        self.apply(&mut cfg);
        cfg.jk_digest = self.jk_digest.or(cfg.jk_digest);
        cfg.gc_kernel = self.gc_kernel.or(cfg.gc_kernel);
        cfg
    }

    /// Resolve the user's `scf_jk` / `jk_aux` into one choice, checking the
    /// `k_builder` spelling next to them (`k_builder` as the user typed it,
    /// so a conflict quotes it; the frontend parses it into the config's
    /// [`KBuilderKind`], which an `"exact"` reference keeps).
    ///
    /// `mode = None` takes `omitted`'s ([`defaults::omitted_jk`]), and a
    /// fitted mode without a `jk_aux` takes its basis, so that `"rijk"`
    /// written out is the fitted default. Errors:
    /// * an unknown `mode`;
    /// * `jk_aux` with `"exact"` or without a `mode` (it would be read by
    ///   nothing);
    /// * `jk_aux` spelled as an opt-out (`"exact"`, `"none"`, `""`, ...),
    ///   which would silently turn the fit off;
    /// * a `jk_aux` that is not a bundled basis;
    /// * any `k_builder` with `"rijk"` (RI-K replaces it);
    /// * a `k_builder` other than `"cosx"` with `"rijcosx"`.
    pub fn resolve(
        mode: Option<&str>,
        jk_aux: Option<&str>,
        k_builder: Option<&str>,
        omitted: &OmittedJk,
        keys: ScfJkKeys,
    ) -> Result<Self, String> {
        let named = mode.is_some();
        let mode = match mode {
            None => omitted.mode,
            Some(m) => ScfJkMode::parse_config_str(m).map_err(|e| format!("{}: {e}", keys.mode))?,
        };
        check_k_builder(mode, k_builder, keys)?;
        let aux = match (mode, jk_aux) {
            (ScfJkMode::Exact, None) => None,
            (ScfJkMode::Exact, Some(a)) => {
                return Err(format!(
                    "{aux} = \"{a}\" is only read with {m} = \"rijk\" or \"rijcosx\"; \
                     {m} = \"exact\" fits nothing. Remove {aux} or choose a fitted mode",
                    aux = keys.aux,
                    m = keys.mode
                ))
            }
            (_, Some(a)) if !named => {
                return Err(format!(
                    "{aux} = \"{a}\" is only read with {m} = \"rijk\" or \"rijcosx\"; name {m} \
                     too",
                    aux = keys.aux,
                    m = keys.mode
                ))
            }
            (_, None) => Some(
                crate::FitBasis::bundled(omitted.aux).map_err(|e| format!("{}: {e}", keys.aux))?,
            ),
            (_, Some(a)) => Some(checked_aux(mode, a, keys)?),
        };
        Ok(Self {
            mode,
            aux,
            jk_digest: None,
            gc_kernel: None,
            reference: ReferenceScf::default(),
        })
    }

    /// Does this choice density-fit the reference SCF at all?
    pub fn is_fitted(&self) -> bool {
        self.mode != ScfJkMode::Exact
    }

    /// Refuse RIJCOSX on a path that honours only four-centre or RI-JK
    /// J/K; `why` says what the path does instead. `"exact"` and `"rijk"`
    /// pass.
    pub fn require_exact_or_rijk(&self, keys: ScfJkKeys, why: &str) -> Result<(), String> {
        if self.mode != ScfJkMode::RiJCosx {
            return Ok(());
        }
        Err(format!(
            "{m} = \"{}\" is refused here: {why}. Use {m} = \"exact\" or \"rijk\"",
            self.mode.as_str(),
            m = keys.mode
        ))
    }

    /// A warning when the JK-fitting basis is neither a JK-fit set (its name
    /// contains "jkfit") nor a generated one: an MP2-fit (`-ri`/`-rifit`)
    /// basis used for K costs mHa-scale error. `None` when there is nothing to
    /// warn about.
    pub fn aux_warning(&self, keys: ScfJkKeys) -> Option<String> {
        let aux = self.aux.as_ref()?.label();
        // A generated set fits the orbital products themselves, so it serves
        // J, K and correlation alike.
        let for_exchange = aux.to_ascii_lowercase().contains("jkfit")
            || ferric_core::basis::acd::kind_of_name(aux).is_some();
        (!for_exchange).then(|| {
            format!(
                "{} = \"{aux}\" is not a JK-fitting set (its name lacks \"jkfit\"); an \
                 MP2/RI-fit basis used for exchange costs mHa-scale error. Prefer \
                 def2-universal-jkfit or a cc-pV*Z-jkfit set",
                keys.aux
            )
        })
    }

    /// The SCF J/K echo of a result printout: `"exact"`,
    /// `"exact, k_builder=link"` (a non-default exchange builder, the
    /// config's `k_builder`, on the four-centre path), or
    /// `"<mode>(<jk aux>)"`.
    pub fn label(&self, k_builder: Option<KBuilderKind>) -> String {
        match (&self.aux, k_builder) {
            (Some(a), _) => format!("{}({a})", self.mode.as_str()),
            (None, Some(kb)) if kb != KBuilderKind::Direct => {
                format!("{}, k_builder={kb}", self.mode.as_str())
            }
            (None, _) => self.mode.as_str().to_string(),
        }
    }

    /// Write this choice into the reference SCF's config. `"exact"` clears
    /// both fit names (a Hartree-Fock reference never auto-defaults them) and
    /// leaves `k_builder` alone.
    pub fn apply(&self, cfg: &mut RhfConfig) {
        match self.mode {
            ScfJkMode::Exact => {
                cfg.df_j_aux = None;
                cfg.df_k_aux = None;
            }
            ScfJkMode::RiJk => {
                cfg.df_j_aux = self.aux.clone().map(AuxBasis::Fit);
                cfg.df_k_aux = self.aux.clone().map(AuxBasis::Fit);
                cfg.k_builder = None;
            }
            ScfJkMode::RiJCosx => {
                cfg.df_j_aux = self.aux.clone().map(AuxBasis::Fit);
                cfg.df_k_aux = None;
                cfg.k_builder = Some(KBuilderKind::Cosx);
            }
        }
    }
}

/// The J/K route a closed-shell HF [`RhfConfig`] actually takes, for run
/// logs: what the SCF builds, not what the input spelled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveJk {
    /// `"exact"`, `"rijk"`, `"rijcosx"`, or `"ri-j"` (RI-J with four-centre
    /// K) / `"mixed"` (any other combination of the raw fields).
    pub mode: &'static str,
    /// The J-fitting basis (`None` for four-centre J).
    pub j_aux: Option<String>,
    /// The K-fitting basis (`None` unless exchange is RI-K).
    pub k_aux: Option<String>,
    /// The pluggable exchange builder the SCF actually uses: `None` when the
    /// four-centre direct builder or RI-K builds K (the SCF ignores, with a
    /// warning, a `k_builder` that density fitting overrides).
    pub k_builder: Option<KBuilderKind>,
}

/// The label of a config's fit, `None` for unset or [`AuxBasis::Off`].
fn fit_label(aux: &Option<AuxBasis>) -> Option<String> {
    aux.as_ref()
        .and_then(AuxBasis::fit)
        .map(|f| f.label().to_string())
}

/// Classify `cfg`'s J/K fields the way the HF solvers act on them
/// (`fock_assembly::resolve_k_builder` for `need_k`, `omega = 0`): unset
/// and [`AuxBasis::Off`] fit nothing; a DF-K overrides `k_builder`, a DF-J
/// alone does not (the builder then supplies K). The fits are named by
/// [`label`](crate::FitBasis::label).
pub fn effective_jk(cfg: &RhfConfig) -> EffectiveJk {
    let (j_aux, k_aux) = (fit_label(&cfg.df_j_aux), fit_label(&cfg.df_k_aux));
    let kb = cfg.k_builder.filter(|k| *k != KBuilderKind::Direct);
    let k_builder = if k_aux.is_some() { None } else { kb };
    let mode = match (&j_aux, &k_aux, k_builder) {
        (None, None, _) => "exact",
        (Some(j), Some(k), _) if j == k => "rijk",
        (Some(_), None, Some(KBuilderKind::Cosx)) => "rijcosx",
        (Some(_), None, _) => "ri-j",
        _ => "mixed",
    };
    EffectiveJk {
        mode,
        j_aux,
        k_aux,
        k_builder,
    }
}

fn check_k_builder(
    mode: ScfJkMode,
    k_builder: Option<&str>,
    keys: ScfJkKeys,
) -> Result<(), String> {
    let (kbk, m) = (keys.k_builder, keys.mode);
    match (mode, k_builder) {
        (ScfJkMode::RiJk, Some(kb)) => Err(format!(
            "{kbk} = \"{kb}\" conflicts with {m} = \"rijk\": RI-K builds the exchange, so \
             {kbk} would be ignored. Remove {kbk}, or use {m} = \"rijcosx\" for COSX"
        )),
        (ScfJkMode::RiJCosx, Some(kb)) if !KBuilderKind::spells_cosx(kb) => Err(format!(
            "{kbk} = \"{kb}\" conflicts with {m} = \"rijcosx\", whose exchange is COSX. \
             Remove {kbk}"
        )),
        _ => Ok(()),
    }
}

fn checked_aux(mode: ScfJkMode, aux: &str, keys: ScfJkKeys) -> Result<crate::FitBasis, String> {
    let name = crate::rhf::normalize_df_aux(aux);
    if name.is_empty() {
        return Err(format!(
            "{k} = \"{aux}\" turns density fitting off, which contradicts {m} = \"{}\"; \
             use {m} = \"exact\" for four-centre J/K",
            mode.as_str(),
            k = keys.aux,
            m = keys.mode
        ));
    }
    crate::FitBasis::bundled(&name).map_err(|e| format!("{} = \"{name}\": {e}", keys.aux))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::df_j::RiJTask;

    /// An MP2-family reference in a basis with no matched JK-fit set.
    fn omitted(task: RiJTask) -> OmittedJk {
        defaults::omitted_jk(defaults::ReferenceClass::Mp2Gradient, task, "sto-3g", None)
    }

    fn resolved(mode: Option<&str>, aux: Option<&str>, kb: Option<&str>) -> ScfJk {
        ScfJk::resolve(mode, aux, kb, &omitted(RiJTask::Energy), ScfJkKeys::PYTHON).unwrap()
    }

    fn err(mode: Option<&str>, aux: Option<&str>, kb: Option<&str>) -> String {
        ScfJk::resolve(mode, aux, kb, &omitted(RiJTask::Energy), ScfJkKeys::PYTHON).unwrap_err()
    }

    fn kind(kb: Option<&str>) -> Option<KBuilderKind> {
        KBuilderKind::parse_opt(kb).unwrap()
    }

    fn applied(jk: &ScfJk, k_builder: Option<&str>) -> RhfConfig {
        let mut cfg = RhfConfig {
            k_builder: kind(k_builder),
            ..Default::default()
        };
        jk.apply(&mut cfg);
        cfg
    }

    /// The gradient reference takes the caller's settings, on this choice's
    /// route, and refuses those its gradient does not differentiate.
    #[test]
    fn the_gradient_reference_is_the_callers_config_or_a_refusal() {
        let base = RhfConfig {
            max_iter: 7,
            level_shift: 0.25,
            check_stability: true,
            ..RhfConfig::gradient_reference(None)
        };
        let jk = ScfJk::exact().with_reference(&base).unwrap();
        let c = jk.on_route(&jk.reference.config(None));
        assert_eq!((c.max_iter, c.level_shift), (7, 0.25));
        assert_eq!(c.ri_j_task, crate::df_j::RiJTask::Geometry);
        assert!(!c.check_stability, "a diagnostic of the final SCF only");
        type Set = fn(&mut RhfConfig);
        let refused: [(&str, Set); 6] = [
            ("smearing", |c| c.smearing_sigma = Some(0.01)),
            ("mom_after_iter", |c| c.mom_after_iter = 3),
            ("xc", |c| c.xc = Some("PBE".into())),
            ("fractional", |c| c.fractional_occ = true),
            ("symmetry", |c| c.symmetry = true),
            ("COSX", |c| c.k_builder = Some(KBuilderKind::Cosx)),
        ];
        for (what, set) in refused {
            let mut c = base.clone();
            set(&mut c);
            let e = ScfJk::exact().with_reference(&c).unwrap_err().to_string();
            assert!(e.contains(what), "{what}: {e}");
        }
    }

    #[test]
    fn unset_takes_the_entry_point_default_and_exact_is_the_untouched_config() {
        let exact = resolved(None, None, Some("link"));
        assert_eq!(exact.mode, ScfJkMode::Exact);
        assert_eq!(exact.aux, None);
        let cfg = applied(&exact, Some("link"));
        let plain = RhfConfig {
            k_builder: Some(KBuilderKind::Link),
            ..Default::default()
        };
        assert_eq!(cfg.df_j_aux, plain.df_j_aux);
        assert_eq!(cfg.df_k_aux, plain.df_k_aux);
        assert_eq!(cfg.k_builder, plain.k_builder);
        let geometry = omitted(RiJTask::Geometry);
        let fitted = ScfJk::resolve(None, None, None, &geometry, ScfJkKeys::PYTHON).unwrap();
        assert_eq!(fitted.mode, ScfJkMode::RiJk);
        let aux = Some("cc-pvtz-jkfit");
        let e = ScfJk::resolve(None, aux, None, &geometry, ScfJkKeys::PYTHON).unwrap_err();
        assert!(e.contains("only read with scf_jk"), "{e}");
    }

    /// `"rijk"` written out takes the basis the fitted default takes.
    #[test]
    fn a_named_mode_without_a_basis_takes_the_matched_one() {
        for task in [RiJTask::Energy, RiJTask::Geometry] {
            let rule =
                defaults::omitted_jk(defaults::ReferenceClass::Mp2Gradient, task, "cc-pVDZ", None);
            for mode in ["rijk", "rijcosx"] {
                let jk = ScfJk::resolve(Some(mode), None, None, &rule, ScfJkKeys::CLI).unwrap();
                assert_eq!(
                    jk.aux.as_ref().map(crate::FitBasis::label),
                    Some("cc-pvtz-jkfit")
                );
            }
        }
    }

    #[test]
    fn rijk_sets_both_fits_to_the_same_jk_basis_and_clears_k_builder() {
        let jk = resolved(Some("rijk"), None, None);
        let cfg = applied(&jk, None);
        assert_eq!(
            cfg.df_j_aux.as_ref().map(crate::options::AuxBasis::label),
            Some(DEFAULT_SCF_JK_AUX)
        );
        assert_eq!(
            cfg.df_k_aux.as_ref().map(crate::options::AuxBasis::label),
            Some(DEFAULT_SCF_JK_AUX)
        );
        assert_eq!(cfg.k_builder, None);
        let named = resolved(Some("rijk"), Some(" cc-pvtz-jkfit "), None);
        assert_eq!(
            named.aux.as_ref().map(crate::FitBasis::label),
            Some("cc-pvtz-jkfit")
        );
        let cfg = applied(&named, None);
        assert_eq!(
            cfg.df_j_aux.as_ref().map(crate::options::AuxBasis::label),
            Some("cc-pvtz-jkfit")
        );
        assert_eq!(
            cfg.df_k_aux.as_ref().map(crate::options::AuxBasis::label),
            Some("cc-pvtz-jkfit")
        );
    }

    #[test]
    fn rijcosx_fits_j_only_and_selects_cosx_exchange() {
        for kb in [None, Some("cosx")] {
            let jk = resolved(Some("rijcosx"), None, kb);
            let cfg = applied(&jk, kb);
            assert_eq!(
                cfg.df_j_aux.as_ref().map(crate::options::AuxBasis::label),
                Some(DEFAULT_SCF_JK_AUX)
            );
            assert_eq!(cfg.df_k_aux, None);
            assert_eq!(cfg.k_builder, Some(KBuilderKind::Cosx));
        }
    }

    #[test]
    fn exact_on_a_config_that_had_fits_clears_them() {
        let mut cfg = RhfConfig {
            df_j_aux: Some(crate::options::AuxBasis::parse(DEFAULT_SCF_JK_AUX).unwrap()),
            df_k_aux: Some(crate::options::AuxBasis::parse(DEFAULT_SCF_JK_AUX).unwrap()),
            ..Default::default()
        };
        resolved(Some("exact"), None, None).apply(&mut cfg);
        assert_eq!((cfg.df_j_aux, cfg.df_k_aux), (None, None));
    }

    #[test]
    fn strict_parse_and_conflicts_are_errors() {
        for bad in ["RIJK", "ri-jk", "rij", "", "cosx", "direct"] {
            assert!(
                err(Some(bad), None, None).contains("scf_jk: unknown value"),
                "{bad}"
            );
        }
        assert!(err(Some("exact"), Some("def2-universal-jkfit"), None).contains("only read"));
        assert!(err(None, Some("def2-universal-jkfit"), None).contains("only read"));
        // The spelling is checked as typed: an unknown one conflicts like any
        // other (the frontend's parse into `KBuilderKind` reports it only
        // where no conflict does, as the solver did before).
        for kb in ["direct", "link", "cosx", "bogus", "COSX"] {
            assert!(
                err(Some("rijk"), None, Some(kb))
                    .contains(&format!("k_builder = \"{kb}\" conflicts")),
                "{kb}"
            );
        }
        for kb in ["direct", "link", "bogus", "COSX"] {
            assert!(
                err(Some("rijcosx"), None, Some(kb))
                    .contains(&format!("k_builder = \"{kb}\" conflicts")),
                "{kb}"
            );
        }
        for off in ["exact", "none", "", "off"] {
            assert!(err(Some("rijk"), Some(off), None).contains("turns density fitting off"));
        }
        assert!(err(Some("rijk"), Some("no-such-jkfit"), None).contains("no-such-jkfit"));
    }

    #[test]
    fn exact_keeps_every_k_builder() {
        for kb in ["direct", "link", "cosx"] {
            let jk = resolved(Some("exact"), None, Some(kb));
            assert_eq!(applied(&jk, Some(kb)).k_builder, kind(Some(kb)));
        }
    }

    #[test]
    fn rijcosx_is_refused_where_only_exact_or_rijk_is_honoured() {
        assert!(resolved(Some("exact"), None, Some("link"))
            .require_exact_or_rijk(ScfJkKeys::PYTHON, OO_BUILDS_EXACT_OR_RIJK)
            .is_ok());
        assert!(resolved(Some("rijk"), None, None)
            .require_exact_or_rijk(ScfJkKeys::PYTHON, OO_BUILDS_EXACT_OR_RIJK)
            .is_ok());
        let e = resolved(Some("rijcosx"), None, None)
            .require_exact_or_rijk(ScfJkKeys::CLI, OO_BUILDS_EXACT_OR_RIJK)
            .unwrap_err();
        assert!(e.contains("[scf] jk = \"rijcosx\" is refused"), "{e}");
        assert!(e.contains("COSX exchange has no OO route"), "{e}");
    }

    #[test]
    fn label_names_a_non_default_exchange_builder_only_on_the_exact_path() {
        let label = |m, kb| resolved(m, None, kb).label(kind(kb));
        assert_eq!(label(None, None), "exact");
        assert_eq!(label(None, Some("direct")), "exact");
        assert_eq!(label(Some("exact"), Some("link")), "exact, k_builder=link");
        assert_eq!(label(Some("exact"), Some("cosx")), "exact, k_builder=cosx");
        assert_eq!(
            label(Some("rijk"), None),
            format!("rijk({DEFAULT_SCF_JK_AUX})")
        );
        assert_eq!(
            label(Some("rijcosx"), Some("cosx")),
            format!("rijcosx({DEFAULT_SCF_JK_AUX})")
        );
    }

    #[test]
    fn a_non_jkfit_aux_is_warned_about() {
        assert_eq!(
            resolved(Some("rijk"), None, None).aux_warning(ScfJkKeys::PYTHON),
            None
        );
        assert_eq!(
            resolved(None, None, None).aux_warning(ScfJkKeys::PYTHON),
            None
        );
        let w = resolved(Some("rijk"), Some("cc-pvdz-ri"), None)
            .aux_warning(ScfJkKeys::CLI)
            .unwrap();
        assert!(
            w.contains("[scf] jk_aux = \"cc-pvdz-ri\" is not a JK-fitting set"),
            "{w}"
        );
    }

    #[test]
    fn effective_jk_reports_what_the_scf_builds() {
        let route = |j: Option<&str>, k: Option<&str>, kb: Option<&str>| {
            effective_jk(&RhfConfig {
                df_j_aux: j.map(|a| crate::options::AuxBasis::parse(a).unwrap()),
                df_k_aux: k.map(|a| crate::options::AuxBasis::parse(a).unwrap()),
                k_builder: kind(kb),
                ..Default::default()
            })
        };
        let jk = Some(DEFAULT_SCF_JK_AUX);
        let e = route(None, None, Some("link"));
        assert_eq!((e.mode, e.k_builder), ("exact", Some(KBuilderKind::Link)));
        assert_eq!(route(Some(""), Some(""), None).mode, "exact");
        assert_eq!(route(None, None, Some("direct")).k_builder, None);
        let e = route(jk, jk, Some("link"));
        assert_eq!((e.mode, e.k_builder), ("rijk", None), "DF-K overrides link");
        let e = route(jk, None, Some("cosx"));
        assert_eq!((e.mode, e.k_builder), ("rijcosx", Some(KBuilderKind::Cosx)));
        let e = route(jk, None, Some("link"));
        assert_eq!((e.mode, e.k_builder), ("ri-j", Some(KBuilderKind::Link)));
        assert_eq!(route(jk, Some("cc-pvtz-jkfit"), None).mode, "mixed");
        assert_eq!(route(None, jk, None).mode, "mixed");
        for m in ["rijk", "rijcosx"] {
            let mut cfg = RhfConfig::default();
            resolved(Some(m), None, None).apply(&mut cfg);
            assert_eq!(effective_jk(&cfg).mode, m);
        }
    }
}
