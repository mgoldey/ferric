//! What an omitted J/K or fitting-set setting means, for both front ends.
//!
//! The CLI and the Python bindings resolve every setting a user leaves out
//! here, so the same calculation asked for either way is the same
//! calculation:
//!
//! | run | omitted J/K |
//! |-----|-------------|
//! | any energy (Hartree-Fock, Kohn-Sham or correlated, any spin) | exact four-centre J and K |
//! | Kohn-Sham optimization, frequencies, MD | RI-J + RI-K on `def2-universal-jkfit` |
//! | MP2-family optimization or frequencies | RI-J + RI-K on [`matched_jk_aux`](super::matched_jk_aux) |
//! | every other optimization or frequencies | exact four-centre J and K |
//!
//! A named setting always wins. A named `k_builder` leaves K unfitted
//! ([`OmittedJk::fits`]), and naming both a builder and a K fit is an error
//! ([`refuse_builder_beside_k_fit`]).
//!
//! An omitted correlation fitting set is the one matched to the orbital
//! basis ([`omitted_ri_aux`]).
//!
//! A fitting set generated from the orbital basis (`"acd"`, `"accd"`) is a
//! named setting, so its names belong where a name becomes a set, ahead of
//! [`omitted_ri_aux`] and [`matched_ri_aux`]; an omitted one never becomes it.

use super::{matched_jk_aux, ScfJkMode, DEFAULT_SCF_JK_AUX};
use crate::df_j::RiJTask;
use crate::options::{AuxBasis, KBuilderKind, ScfOptions};
use crate::rhf::RhfConfig;
use ferric_core::mol::Atom;

/// What a run's reference SCF is, as far as its omitted J/K settings go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceClass {
    /// Hartree-Fock, or the reference of a gradient that differentiates a
    /// four-centre SCF only.
    HartreeFock,
    /// Hartree-Fock under an MP2-family gradient, which differentiates a
    /// four-centre or an RI-JK reference.
    Mp2Gradient,
    /// Kohn-Sham.
    KohnSham,
}

impl ReferenceClass {
    /// [`KohnSham`](Self::KohnSham) with a functional, else
    /// [`HartreeFock`](Self::HartreeFock).
    pub fn of_functional(xc: Option<&str>) -> Self {
        if xc.is_some() {
            Self::KohnSham
        } else {
            Self::HartreeFock
        }
    }
}

/// How the reference SCF builds J and K when the caller leaves it out, and
/// why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmittedJk {
    /// The J/K mode.
    pub mode: ScfJkMode,
    /// The JK-fitting basis of a fitted mode, also when the caller names the
    /// mode and leaves out the basis.
    pub aux: &'static str,
    /// One phrase naming the rule that chose `mode`.
    pub why: String,
}

/// The one rule of the module table. `exact_because` names a setting that
/// needs four-centre integrals, which then also decides a geometry task.
pub fn omitted_jk(
    reference: ReferenceClass,
    task: RiJTask,
    orbital: &str,
    exact_because: Option<String>,
) -> OmittedJk {
    let (mode, why) = match (task, exact_because, reference) {
        (RiJTask::Energy, _, _) => (ScfJkMode::Exact, "the default of every energy".into()),
        (_, Some(why), _) => (ScfJkMode::Exact, why),
        (_, None, ReferenceClass::HartreeFock) => (
            ScfJkMode::Exact,
            "the default of a Hartree-Fock reference".into(),
        ),
        (_, None, ReferenceClass::Mp2Gradient) => (
            ScfJkMode::RiJk,
            "the default of MP2-family optimizations and frequencies; an energy defaults to exact"
                .into(),
        ),
        (_, None, ReferenceClass::KohnSham) => (
            ScfJkMode::RiJk,
            "the default of Kohn-Sham optimizations, frequencies and MD; an energy defaults to \
             exact"
                .into(),
        ),
    };
    OmittedJk {
        mode,
        aux: match reference {
            ReferenceClass::KohnSham => DEFAULT_SCF_JK_AUX,
            _ => matched_jk_aux(orbital),
        },
        why,
    }
}

impl OmittedJk {
    /// The default fitting basis (`None` for the exact mode).
    pub fn fit(&self) -> Result<Option<crate::FitBasis>, String> {
        (self.mode != ScfJkMode::Exact)
            .then(|| crate::FitBasis::bundled(self.aux).map_err(|e| e.to_string()))
            .transpose()
    }

    /// `(df_j_aux, df_k_aux)` of an SCF whose keys are `j` and `k` beside
    /// `k_builder`: a given one is kept, an omitted one follows this rule.
    ///
    /// * A fitted default leaves K omitted next to a named `k_builder`, which
    ///   then builds it.
    /// * `k_keeps_fit` (another key of a range-separated functional keeps one
    ///   exchange band on a fitter) leaves K omitted too: the solver fits
    ///   that band and no other.
    /// * On an exact run they stay omitted, which every solver builds exactly.
    pub fn fits(
        &self,
        k_builder: Option<KBuilderKind>,
        (j, k): (Option<AuxBasis>, Option<AuxBasis>),
        k_keeps_fit: bool,
    ) -> Result<(Option<AuxBasis>, Option<AuxBasis>), String> {
        let unset = self.fit()?.map(AuxBasis::Fit);
        let unset_k = unset
            .clone()
            .filter(|_| k_builder.is_none() && !k_keeps_fit);
        Ok((j.or(unset), k.or(unset_k)))
    }

    /// [`fits`](Self::fits) on a lowered config.
    pub fn fill(&self, cfg: &mut RhfConfig) -> Result<(), String> {
        let keeps = keeps_a_fitter(
            cfg.rsh_sr_exchange,
            cfg.rsh_lr_exchange,
            cfg.rsh_lr_anchor.is_some(),
            cfg.rsh_sr_ace,
        );
        let given = (cfg.df_j_aux.take(), cfg.df_k_aux.take());
        (cfg.df_j_aux, cfg.df_k_aux) = self.fits(cfg.k_builder, given, keeps)?;
        Ok(())
    }

    /// The run-log line of a run whose omitted Coulomb fit (`key`, as the
    /// front end spells it) took a fitted default, which an energy does not.
    /// `cfg` is the filled config; `None` when the default is exact.
    pub fn fitted_line(&self, key: &str, cfg: &RhfConfig) -> Option<String> {
        if self.mode == ScfJkMode::Exact {
            return None;
        }
        let j = cfg.df_j_aux.as_ref()?.fit()?;
        let k = cfg.df_k_aux.as_ref().and_then(AuxBasis::fit);
        Some(format!(
            "SCF J/K: {} on {} ({key} omitted: {})",
            if k.is_some() { "RI-J + RI-K" } else { "RI-J" },
            j.label(),
            self.why
        ))
    }
}

impl ScfOptions {
    /// [`OmittedJk::fits`] on options not lowered yet, after refusing a
    /// builder named next to a K fit ([`refuse_builder_beside_k_fit`]): what
    /// both front ends call. `rsh_sr_exchange` or `rsh_lr_exchange` written as
    /// `"fitted"` names RI-K: an omitted `df_k_aux` is then the default
    /// JK-fit set, not exact exchange.
    pub fn fill_omitted_jk(&mut self, omitted: &OmittedJk) -> Result<(), String> {
        refuse_builder_beside_k_fit(self.k_builder, self.df_k_aux.as_ref())?;
        let names_a_fit = self.rsh_sr_exchange == Some(crate::RshSrExchange::Fitted)
            || self.rsh_lr_exchange == Some(crate::RshLrExchange::Fitted);
        if names_a_fit && self.k_builder.is_none() && self.df_k_aux.is_none() {
            self.df_k_aux = Some(AuxBasis::default_jk());
        }
        let keeps = keeps_a_fitter(
            self.rsh_sr_exchange.unwrap_or_default(),
            self.rsh_lr_exchange.unwrap_or_default(),
            self.rsh_lr_anchor.is_some(),
            self.rsh_sr_ace,
        );
        let given = (self.df_j_aux.take(), self.df_k_aux.take());
        (self.df_j_aux, self.df_k_aux) = omitted.fits(self.k_builder, given, keeps)?;
        Ok(())
    }
}

/// Fill the J/K fits `cfg` leaves out, for the reference its functional
/// (`cfg.xc`) and its task (`cfg.ri_j_task`) name: a fit for a Kohn-Sham
/// geometry task, nothing for an energy. MP2-family gradients resolve through
/// [`ScfJk::resolve`](super::ScfJk::resolve) instead.
pub fn fill_omitted_fits(cfg: &mut RhfConfig) -> Result<(), String> {
    let reference = ReferenceClass::of_functional(cfg.xc.as_deref());
    omitted_jk(reference, cfg.ri_j_task, "", None).fill(cfg)
}

/// Whether an `rsh_*` setting keeps one band of a range-separated exchange
/// on a density fitter.
fn keeps_a_fitter(
    sr: crate::RshSrExchange,
    lr: crate::RshLrExchange,
    anchored: bool,
    sr_ace: Option<usize>,
) -> bool {
    sr != crate::RshSrExchange::Fitted
        || lr != crate::RshLrExchange::Fitted
        || anchored
        || sr_ace.is_some()
}

/// A named `k_builder` next to a named K fit asks for two exchange builders.
pub fn refuse_builder_beside_k_fit(
    k_builder: Option<KBuilderKind>,
    df_k_aux: Option<&AuxBasis>,
) -> Result<(), String> {
    match (k_builder, df_k_aux.and_then(AuxBasis::fit)) {
        (Some(kb), Some(fit)) => Err(format!(
            "k_builder = \"{kb}\" and df_k_aux = \"{}\" name two different exchange builders. \
             Remove df_k_aux to run {kb}, or k_builder to run RI-K",
            fit.label()
        )),
        _ => Ok(()),
    }
}

/// The correlation fitting set a run without a matched one falls back to.
pub const UNMATCHED_RI_AUX: &str = "cc-pvdz-ri";

/// The bundled RI (MP2-fit) set matched to the bundled orbital basis
/// `orbital`, or `None` when none is.
///
/// ```
/// use ferric_scf::scf_jk::defaults::matched_ri_aux;
/// assert_eq!(matched_ri_aux("def2-TZVP"), Some("def2-tzvp-rifit"));
/// assert_eq!(matched_ri_aux("cc-pvdz"), Some("cc-pvdz-ri"));
/// assert_eq!(matched_ri_aux("sto-3g"), None);
/// ```
pub fn matched_ri_aux(orbital: &str) -> Option<&'static str> {
    let stem = ferric_core::basis::bundled_stem(orbital.trim())?;
    ["-ri", "-rifit"]
        .iter()
        .find_map(|suffix| ferric_core::basis::bundled_stem(&format!("{stem}{suffix}")))
}

/// The fitting set of a correlation method whose `auxbasis` is omitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmittedRiAux {
    /// The set to run with.
    pub name: &'static str,
    /// What to tell the user when `name` is not matched to the orbital basis.
    pub warning: Option<String>,
}

/// [`matched_ri_aux`] where it covers every element of `atoms`, else
/// [`UNMATCHED_RI_AUX`] with a warning that names sets to choose from.
///
/// An orbital basis with no matched set would better be refused, but runs
/// that leave `auxbasis` out worked before the matched sets were the default.
pub fn omitted_ri_aux(orbital: &str, atoms: &[Atom]) -> OmittedRiAux {
    let missing = |aux: &str| {
        let set = ferric_core::basis::bundled(aux).ok()?;
        atoms.iter().find(|a| set.for_element(a.z).is_none())
    };
    let matched = matched_ri_aux(orbital);
    let gap = match matched {
        Some(name) => match missing(name) {
            None => {
                return OmittedRiAux {
                    name,
                    warning: None,
                }
            }
            Some(a) => format!("{name}, the set matched to {orbital}, has no {}", a.symbol),
        },
        None => format!("no RI set matched to the orbital basis \"{orbital}\" is bundled"),
    };
    // Neither set covers the molecule: the matched one, whose refusal at
    // basis setup names the element.
    let name = matched
        .filter(|_| missing(UNMATCHED_RI_AUX).is_some())
        .unwrap_or(UNMATCHED_RI_AUX);
    OmittedRiAux {
        name,
        warning: Some(format!(
            "auxbasis is omitted and {gap}: the correlation energy is fitted on {name}. The \
             larger the orbital basis, the larger its error (water / aug-cc-pVTZ: 1.2 mHa). \
             Name a set as large as the orbital basis or larger, for example def2-svp-rifit, \
             def2-tzvp-rifit, cc-pvtz-rifit or def2-qzvp-rifit, or generate one from the \
             orbital basis: auxbasis = \"accd\" in an input file, BasisSet.generate_aux in Python"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::mol::Molecule;

    const CLASSES: [ReferenceClass; 3] = [
        ReferenceClass::HartreeFock,
        ReferenceClass::Mp2Gradient,
        ReferenceClass::KohnSham,
    ];

    fn jk() -> Option<AuxBasis> {
        Some(AuxBasis::default_jk())
    }

    /// Every row of the module table.
    #[test]
    fn energies_are_exact_and_geometries_keep_their_fits() {
        for class in CLASSES {
            let e = omitted_jk(class, RiJTask::Energy, "cc-pvtz", None);
            assert_eq!((e.mode, e.fit().unwrap()), (ScfJkMode::Exact, None));
        }
        let geo = |class| omitted_jk(class, RiJTask::Geometry, "cc-pVTZ", None);
        assert_eq!(geo(CLASSES[0]).mode, ScfJkMode::Exact);
        let mp2 = geo(CLASSES[1]);
        assert_eq!((mp2.mode, mp2.aux), (ScfJkMode::RiJk, "cc-pvtz-jkfit"));
        let ks = geo(CLASSES[2]);
        assert_eq!((ks.mode, ks.aux), (ScfJkMode::RiJk, DEFAULT_SCF_JK_AUX));
        for fitted in [&mp2, &ks] {
            assert!(fitted.why.contains("an energy defaults to exact"));
        }
        // A key only the four-centre route reads keeps a gradient exact.
        let kept = omitted_jk(
            CLASSES[1],
            RiJTask::Geometry,
            "cc-pvtz",
            Some("[scf] eri".into()),
        );
        assert_eq!((kept.mode, &*kept.why), (ScfJkMode::Exact, "[scf] eri"));
    }

    /// Given fits are kept, omitted ones follow the rule, and a named builder
    /// is not overridden by a default fit.
    #[test]
    fn omitted_fits_are_filled_and_given_ones_kept() {
        let ks = |task| omitted_jk(ReferenceClass::KohnSham, task, "", None);
        let off = Some(AuxBasis::Off);
        let (energy, geometry) = (ks(RiJTask::Energy), ks(RiJTask::Geometry));
        let none = (None, None);
        assert_eq!(
            energy.fits(None, none.clone(), false).unwrap(),
            none.clone()
        );
        assert_eq!(
            geometry.fits(None, none.clone(), false).unwrap(),
            (jk(), jk())
        );
        for kb in [KBuilderKind::Direct, KBuilderKind::Link, KBuilderKind::Cosx] {
            let k = |rule: &OmittedJk| rule.fits(Some(kb), none.clone(), false).unwrap().1;
            assert_eq!((k(&energy), k(&geometry)), (None, None));
        }
        assert_eq!(
            geometry.fits(None, none.clone(), true).unwrap(),
            (jk(), None)
        );
        assert_eq!(
            energy.fits(None, (jk(), None), false).unwrap(),
            (jk(), None)
        );
        assert_eq!(
            geometry
                .fits(None, (off.clone(), off.clone()), false)
                .unwrap(),
            (off.clone(), off)
        );
        let hf = omitted_jk(ReferenceClass::HartreeFock, RiJTask::Geometry, "", None);
        assert_eq!(hf.fits(None, none, false).unwrap(), (None, None));
    }

    /// Only a run that took a fitted default says so.
    #[test]
    fn a_fitted_default_is_logged() {
        let line = |task| {
            let mut cfg = RhfConfig::default().with_xc("PBE");
            let rule = omitted_jk(ReferenceClass::KohnSham, task, "", None);
            rule.fill(&mut cfg).unwrap();
            rule.fitted_line("df_j_aux", &cfg)
        };
        assert_eq!(line(RiJTask::Energy), None);
        let text = line(RiJTask::Geometry).unwrap();
        assert!(
            text.contains("RI-J + RI-K on def2-universal-jkfit (df_j_aux omitted: ")
                && text.contains("an energy defaults to exact"),
            "{text}"
        );
    }

    /// `"fitted"` written out for a range-separated band is not overwritten by
    /// the exact default.
    #[test]
    fn a_named_fitted_band_is_fitted() {
        let energy = omitted_jk(ReferenceClass::KohnSham, RiJTask::Energy, "", None);
        let k = |mut o: ScfOptions| {
            o.fill_omitted_jk(&energy).unwrap();
            o.df_k_aux
        };
        assert_eq!(k(ScfOptions::default()), None);
        assert_eq!(
            k(ScfOptions {
                rsh_lr_exchange: Some(crate::RshLrExchange::Fitted),
                ..Default::default()
            }),
            jk()
        );
        assert_eq!(
            k(ScfOptions {
                rsh_sr_exchange: Some(crate::RshSrExchange::Fitted),
                ..Default::default()
            }),
            jk()
        );
    }

    #[test]
    fn a_builder_beside_a_named_k_fit_is_an_error() {
        let e = refuse_builder_beside_k_fit(Some(KBuilderKind::Link), jk().as_ref()).unwrap_err();
        assert!(
            e.contains("link") && e.contains("def2-universal-jkfit"),
            "{e}"
        );
        assert!(refuse_builder_beside_k_fit(Some(KBuilderKind::Link), None).is_ok());
        assert!(
            refuse_builder_beside_k_fit(Some(KBuilderKind::Cosx), Some(&AuxBasis::Off)).is_ok()
        );
        assert!(refuse_builder_beside_k_fit(None, jk().as_ref()).is_ok());
    }

    /// Every bundled Dunning and Karlsruhe orbital set has a matched RI set
    /// that loads; the other families fall back with a warning.
    #[test]
    fn the_matched_ri_sets_are_bundled() {
        for (orbital, want) in [
            ("cc-pVDZ", Some("cc-pvdz-ri")),
            ("cc-pvtz", Some("cc-pvtz-rifit")),
            ("aug-cc-pvtz", Some("aug-cc-pvtz-rifit")),
            ("aug-cc-pvqz-pp", Some("aug-cc-pvqz-pp-rifit")),
            ("def2-svp", Some("def2-svp-rifit")),
            ("def2-tzvpp", Some("def2-tzvpp-rifit")),
            ("def2-qzvppd", Some("def2-qzvppd-rifit")),
            ("sto-3g", None),
            ("6-31g*", None),
            ("pcseg-2", None),
            ("cc-pvtz-f12", None),
            ("not-a-basis", None),
        ] {
            assert_eq!(matched_ri_aux(orbital), want, "{orbital}");
            if let Some(aux) = want {
                assert!(ferric_core::basis::bundled(aux).is_ok(), "{aux}");
            }
        }
    }

    #[test]
    fn an_unmatched_basis_or_element_keeps_the_old_set_with_a_warning() {
        let atoms = |s: &str| {
            let xyz = format!("2\nx\n{s} 0 0 0\nH 0 0 1.5\n");
            Molecule::parse_xyz(&xyz, 0, 1).unwrap().atoms
        };
        let water = atoms("F");
        let got = omitted_ri_aux("def2-tzvp", &water);
        assert_eq!((got.name, got.warning), ("def2-tzvp-rifit", None));
        let got = omitted_ri_aux("6-31g", &water);
        assert_eq!(got.name, UNMATCHED_RI_AUX);
        let warning = got.warning.unwrap();
        // A generated set is offered, never taken by itself.
        assert!(warning.contains("6-31g") && warning.contains("\"accd\""));
        // aug-cc-pvqz-rifit has no Na; the old set has.
        let got = omitted_ri_aux("aug-cc-pvqz", &atoms("Na"));
        assert_eq!(got.name, UNMATCHED_RI_AUX);
        assert!(got.warning.unwrap().contains("has no Na"));
        // Neither covers potassium in cc-pVDZ: the matched name, whose
        // refusal at basis setup names the element.
        assert_eq!(omitted_ri_aux("cc-pvtz", &atoms("K")).name, "cc-pvtz-rifit");
    }
}
