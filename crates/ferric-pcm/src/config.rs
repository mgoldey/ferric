//! PCM configuration surface, threaded through the SCF configs (analogous
//! to `ferric_core::external_potential::ExternalPotential`).

use serde::{Deserialize, Serialize};

use ferric_core::FerricError;

use crate::cavity::{CavityConfig, Tessera};
use crate::matrices::SdKind;

/// Named solvents and their dielectric constants at 298 K, the ONE table
/// behind [`PcmConfig::for_solvent`] (and so behind both the CLI's `[pcm]
/// solvent` key and the Python `solvent=` kwarg). Names are matched
/// case-insensitively. `"dcm"` is an alias of `"dichloromethane"`.
pub const NAMED_SOLVENTS: &[(&str, f64)] = &[
    ("water", 78.4),
    ("dmso", 46.7),
    ("methanol", 32.6),
    ("ethanol", 24.9),
    ("acetone", 20.7),
    ("dichloromethane", 8.93),
    ("dcm", 8.93),
    ("thf", 7.43),
    ("chloroform", 4.71),
    ("toluene", 2.38),
    ("hexane", 1.88),
];

/// Refractive indices `n_D` (20 °C) of the [`NAMED_SOLVENTS`], the source of
/// the optical dielectric `ε∞ = n²` of a nonequilibrium response
/// ([`solvent_eps_optical`]). Values: the Minnesota Solvent Descriptor
/// Database (Winget, Dolney, Giesen, Cramer, Truhlar), the first column of
/// PySCF `solvent/_solvent_data.py`'s `solvent_db`, which PySCF squares into
/// `eps_optical` the same way. `"hexane"` is n-hexane.
pub const NAMED_SOLVENT_REFRACTIVE_INDEX: &[(&str, f64)] = &[
    ("water", 1.3328),
    ("dmso", 1.4783),
    ("methanol", 1.3288),
    ("ethanol", 1.3611),
    ("acetone", 1.3588),
    ("dichloromethane", 1.4242),
    ("dcm", 1.4242),
    ("thf", 1.4050),
    ("chloroform", 1.4459),
    ("toluene", 1.4961),
    ("hexane", 1.3749),
];

/// Optical dielectric constant `n²` of a named solvent from
/// [`NAMED_SOLVENT_REFRACTIVE_INDEX`] (case-insensitive), or `None`, capped
/// at the solvent's static dielectric from [`NAMED_SOLVENTS`]: the two tables
/// come from different sources, and for hexane `n² = 1.890` exceeds the
/// tabulated `ε = 1.88` (a nonpolar solvent has `ε ≈ n²`), so hexane's
/// optical dielectric is 1.88.
pub fn solvent_eps_optical(name: &str) -> Option<f64> {
    let key = name.trim().to_ascii_lowercase();
    let n2 = NAMED_SOLVENT_REFRACTIVE_INDEX
        .iter()
        .find(|(n, _)| *n == key)
        .map(|(_, n)| n * n)?;
    Some(solvent_epsilon(name).map_or(n2, |eps| n2.min(eps)))
}

/// Lebedev orders the PCM cavity (`cavity::build_cavity`) and the
/// Gaussian-smeared S/D ξ table support: every
/// [`ferric_quadrature::lebedev::SUPPORTED_ORDERS`] entry except the three
/// rules with negative weights
/// ([`ferric_quadrature::lebedev::NEGATIVE_WEIGHT_ORDERS`]: 74, 230, 266),
/// whose weights would give tesserae of negative area. PySCF's `pcm.py`
/// `XI` table, the source of the ξ values, omits the same three.
pub const SUPPORTED_LEBEDEV_ORDERS: [usize; 29] =
    ferric_quadrature::lebedev::POSITIVE_WEIGHT_ORDERS;

/// Dielectric constant of a named solvent from [`NAMED_SOLVENTS`]
/// (case-insensitive, surrounding whitespace ignored), or `None`.
pub fn solvent_epsilon(name: &str) -> Option<f64> {
    let key = name.trim().to_ascii_lowercase();
    NAMED_SOLVENTS
        .iter()
        .find(|(n, _)| *n == key)
        .map(|(_, eps)| *eps)
}

/// Configuration for an IEF-PCM implicit-solvent calculation.
///
/// `None` (in the consuming `RhfConfig.pcm: Option<PcmConfig>` field) means
/// "no solvent" and MUST be byte-identical to a vacuum calculation — see
/// the `pcm_none_matches_vacuum_*` regression tests in `ferric-scf`.
///
/// `#[serde(deny_unknown_fields)]` per the repo's config-honesty convention:
/// a typo'd TOML key must hard-error, never silently no-op.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PcmConfig {
    /// Solvent dielectric constant (must be > 1.0; e.g. water = 78.4).
    pub epsilon: f64,
    /// Scale factor applied to modified Bondi van der Waals radii when building the
    /// cavity spheres. Default 1.2 (matches PySCF/Q-Chem convention).
    #[serde(default = "default_vdw_scale")]
    pub vdw_scale: f64,
    /// Lebedev order used to tessellate each atomic sphere, one of
    /// [`SUPPORTED_LEBEDEV_ORDERS`]. Default 110.
    #[serde(default = "default_lebedev_order")]
    pub lebedev_order: usize,
    /// Boundary-element S/D matrix formulation. Default
    /// [`SdKind::GaussianSmeared`] (PySCF `pcm.py` convention, added
    /// 2026-07-19 -- see `matrices.rs`'s module doc). [`SdKind::PointCharge`]
    /// reproduces the original bare-point-charge formula this crate shipped
    /// with.
    #[serde(default)]
    pub sd_kind: SdKind,
    /// How the solute potential at a tessera, and the reaction-field
    /// operator from the tessera charges, are evaluated. Default
    /// [`ProbeKind::Point`]. [`ProbeKind::GaussianSmeared`] is PySCF
    /// `pcm.py`'s convention (see [`ProbeKind`]).
    #[serde(default)]
    pub probe: ProbeKind,
    /// An explicit cavity to use instead of building one from the molecule.
    /// `None` (the default) builds the cavity from `vdw_scale` and
    /// `lebedev_order`. `Some(tess)` uses `tess` as given and IGNORES
    /// `vdw_scale` and `lebedev_order`; every [`Tessera`] field that the S/D
    /// matrices read (`position`, `normal`, `area`, `sphere_radius`,
    /// `charge_exp`, `switch_fun`) must be set. This exists so another
    /// code's cavity can be injected to test the solver separately from the
    /// cavity construction (`crates/ferric-scf/tests/validation_pcm.rs`).
    /// Not settable from TOML.
    #[serde(skip)]
    pub cavity: Option<Vec<Tessera>>,
}

impl PcmConfig {
    /// Whether `other` describes the same solvation model: dielectric, S/D
    /// formulation, probe and cavity (the explicit tesserae if either has
    /// them, else `vdw_scale` and `lebedev_order`). Used to check that a
    /// response calculation sees the cavity its reference was converged in.
    pub fn same_model(&self, other: &Self) -> bool {
        let cavity = match (&self.cavity, &other.cavity) {
            (None, None) => {
                self.vdw_scale == other.vdw_scale && self.lebedev_order == other.lebedev_order
            }
            (Some(a), Some(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| {
                        // Every field the S and D matrices read.
                        x.position == y.position
                            && x.normal == y.normal
                            && x.area == y.area
                            && x.sphere_radius == y.sphere_radius
                            && x.charge_exp == y.charge_exp
                            && x.switch_fun == y.switch_fun
                    })
            }
            _ => false,
        };
        cavity
            && self.epsilon == other.epsilon
            && self.sd_kind == other.sd_kind
            && self.probe == other.probe
    }
}

/// How the tessera charges couple to the solute's charge density.
///
/// * [`ProbeKind::Point`]: each tessera is a point charge. The potential at
///   tessera `k` is `Σ_A Z_A/|r_k − R_A| − Σ_μν D_μν ⟨μ|1/|r − r_k||ν⟩` and
///   the reaction-field operator is `Σ_k q_k ⟨μ|−1/|r − r_k||ν⟩`.
/// * [`ProbeKind::GaussianSmeared`]: each tessera is a normalized Gaussian
///   charge of exponent `charge_exp²` (the same Gaussian the
///   [`SdKind::GaussianSmeared`] S/D matrices assume), so every `1/r` above
///   becomes `erf(ξ_k r)/r`. This is PySCF `pcm.py`'s `_get_v`/`_get_vmat`/
///   `v_grids_n` (int3c2e/int2c2e against `fakemol_for_charges(expnt=ξ²)`).
///   It changes the solvation energy by ~1e-6 Ha on water and NH3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ProbeKind {
    /// Tesserae couple as point charges (`1/r` kernels). The default.
    #[default]
    Point,
    /// Tesserae couple as normalized Gaussian charges (`erf(ξ_k r)/r` kernels).
    GaussianSmeared,
}

fn default_vdw_scale() -> f64 {
    1.2
}
fn default_lebedev_order() -> usize {
    110
}

impl Default for PcmConfig {
    /// Defaults to water (ε = 78.4) — the most common PCM solvent.
    fn default() -> Self {
        Self::water()
    }
}

impl PcmConfig {
    /// Water at room temperature — the standard PCM validation solvent.
    pub fn water() -> Self {
        Self {
            epsilon: 78.4,
            vdw_scale: default_vdw_scale(),
            lebedev_order: default_lebedev_order(),
            sd_kind: SdKind::default(),
            probe: ProbeKind::default(),
            cavity: None,
        }
    }

    /// IEF-PCM in the named solvent, every other knob at its default.
    ///
    /// The single solvent table shared by the CLI's `[pcm] solvent` key and
    /// the Python `solvent=` kwarg ([`NAMED_SOLVENTS`], dielectric constants
    /// at 298 K; case-insensitive). An unrecognised name is an ERROR, never a
    /// silent fallback to vacuum or to water: either would look like a
    /// successful solvated run of a different solvent.
    pub fn for_solvent(name: &str) -> Result<Self, FerricError> {
        let epsilon = solvent_epsilon(name).ok_or_else(|| {
            let known: Vec<&str> = NAMED_SOLVENTS.iter().map(|(n, _)| *n).collect();
            FerricError::General(format!(
                "solvent '{name}' not recognised; known solvents: {}. Give a dielectric \
                 constant directly instead for any other solvent",
                known.join(", ")
            ))
        })?;
        Self::with_epsilon(epsilon)
    }

    /// IEF-PCM at dielectric constant `epsilon`, every other knob at its
    /// default. `epsilon` must be finite and `> 1.0` (1.0 is vacuum). NaN and
    /// infinity are refused explicitly: `NaN <= 1.0` and `inf <= 1.0` are both
    /// false, so a bare comparison would let them through to fail later inside
    /// the cavity solve.
    pub fn with_epsilon(epsilon: f64) -> Result<Self, FerricError> {
        if !epsilon.is_finite() || epsilon <= 1.0 {
            return Err(FerricError::General(format!(
                "PCM dielectric must be > 1.0 and finite, got {epsilon} (vacuum is 1.0; \
                 omit the solvent for no solvation)"
            )));
        }
        Ok(Self {
            epsilon,
            ..Self::water()
        })
    }

    /// Set the per-sphere Lebedev order, refusing any order outside
    /// [`SUPPORTED_LEBEDEV_ORDERS`] (the set the cavity and Gaussian-ξ tables
    /// support) up front rather than as an error from inside SCF setup.
    pub fn with_lebedev_order(mut self, order: usize) -> Result<Self, FerricError> {
        if !SUPPORTED_LEBEDEV_ORDERS.contains(&order) {
            return Err(FerricError::General(format!(
                "PCM lebedev_order must be one of {SUPPORTED_LEBEDEV_ORDERS:?}; got {order}"
            )));
        }
        self.lebedev_order = order;
        Ok(self)
    }

    pub fn cavity_config(&self) -> CavityConfig {
        CavityConfig {
            vdw_scale: self.vdw_scale,
            lebedev_order: self.lebedev_order,
            skip_ghost_atoms: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deny_unknown_fields_rejects_typo() {
        let toml_str = r#"
            epsilon = 78.4
            vdwscale = 1.2
        "#;
        let result: Result<PcmConfig, _> = toml::from_str(toml_str);
        assert!(result.is_err(), "typo'd key 'vdwscale' should be rejected");
    }

    #[test]
    fn for_solvent_matches_the_table_and_is_case_insensitive() {
        assert_eq!(PcmConfig::for_solvent("water").unwrap().epsilon, 78.4);
        assert_eq!(PcmConfig::for_solvent("  Water ").unwrap().epsilon, 78.4);
        assert_eq!(
            PcmConfig::for_solvent("DCM").unwrap().epsilon,
            PcmConfig::for_solvent("dichloromethane").unwrap().epsilon
        );
        // Every other knob stays at the water() default.
        let c = PcmConfig::for_solvent("toluene").unwrap();
        let w = PcmConfig::water();
        assert_eq!(c.epsilon, 2.38);
        assert_eq!(c.vdw_scale, w.vdw_scale);
        assert_eq!(c.lebedev_order, w.lebedev_order);
    }

    /// Catches: a solvent added to one table and not the other, or an
    /// optical dielectric above the static one.
    #[test]
    fn every_named_solvent_has_an_optical_dielectric_at_most_its_static_one() {
        assert_eq!(NAMED_SOLVENTS.len(), NAMED_SOLVENT_REFRACTIVE_INDEX.len());
        for (name, eps) in NAMED_SOLVENTS {
            let opt = solvent_eps_optical(name).unwrap_or_else(|| panic!("{name}"));
            assert!(
                opt > 1.0 && opt <= *eps,
                "{name}: eps_inf {opt} vs eps {eps}"
            );
        }
        assert_eq!(solvent_eps_optical("hexane"), Some(1.88));
        assert!((solvent_eps_optical(" Water ").unwrap() - 1.776_355_84).abs() < 1e-12);
        assert!(solvent_eps_optical("watr").is_none());
    }

    #[test]
    fn unknown_solvent_is_an_error_naming_it() {
        let e = PcmConfig::for_solvent("watr").unwrap_err().to_string();
        assert!(e.contains("'watr' not recognised"), "{e}");
        assert!(
            e.contains("water"),
            "the message must list the known names: {e}"
        );
    }

    #[test]
    fn with_epsilon_refuses_vacuum_and_non_finite() {
        for eps in [1.0, 0.5, -3.0, f64::NAN, f64::INFINITY] {
            assert!(PcmConfig::with_epsilon(eps).is_err(), "{eps} accepted");
        }
        assert_eq!(PcmConfig::with_epsilon(4.0).unwrap().epsilon, 4.0);
    }

    /// Catches: a PCM order list that drifts from the Lebedev lookup, admits
    /// a negative-weight rule, or lacks a ξ value for one of its orders.
    #[test]
    fn pcm_orders_are_the_positive_weight_lebedev_orders() {
        use ferric_quadrature::lebedev::{lebedev, NEGATIVE_WEIGHT_ORDERS, SUPPORTED_ORDERS};
        let expected: Vec<usize> = SUPPORTED_ORDERS
            .iter()
            .copied()
            .filter(|o| !NEGATIVE_WEIGHT_ORDERS.contains(o))
            .collect();
        assert_eq!(SUPPORTED_LEBEDEV_ORDERS.to_vec(), expected);
        for order in SUPPORTED_ORDERS {
            let xi = crate::matrices::gaussian_xi_table(order);
            if SUPPORTED_LEBEDEV_ORDERS.contains(&order) {
                assert!(lebedev(order).1.iter().all(|&w| w > 0.0), "{order}");
                let xi = xi.unwrap();
                assert!((4.8..4.92).contains(&xi), "{order}: xi {xi}");
            } else {
                assert!(xi.is_err(), "{order}");
            }
        }
    }

    #[test]
    fn with_lebedev_order_refuses_unsupported_orders() {
        for order in [0, 7, 74, 230, 266, 6000] {
            assert!(PcmConfig::water().with_lebedev_order(order).is_err());
        }
        for order in SUPPORTED_LEBEDEV_ORDERS {
            assert_eq!(
                PcmConfig::water()
                    .with_lebedev_order(order)
                    .unwrap()
                    .lebedev_order,
                order
            );
        }
    }

    #[test]
    fn removed_inner_iters_key_is_rejected() {
        // PCM charges are solved exactly from the current density every SCF
        // iteration; there is no inner loop to configure.
        let r: Result<PcmConfig, _> = toml::from_str("epsilon = 78.4\ninner_iters = 3\n");
        assert!(r.is_err(), "inner_iters must be an unknown field");
    }

    #[test]
    fn defaults_fill_in_when_omitted() {
        let toml_str = "epsilon = 78.4\n";
        let cfg: PcmConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.vdw_scale, 1.2);
        assert_eq!(cfg.lebedev_order, 110);
        assert_eq!(cfg.probe, ProbeKind::Point);
        assert!(cfg.cavity.is_none());
    }

    /// Catches: an explicit cavity whose S/D-relevant fields differ (here the
    /// switching function, which changes the S diagonal) being accepted as the
    /// reference's model, and an unchanged explicit cavity being refused.
    #[test]
    fn same_model_compares_every_tessera_field_the_matrices_read() {
        let t = |switch_fun: f64| crate::Tessera {
            position: [0.0, 0.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            area: 0.5,
            sphere_radius: 2.0,
            atom_index: 0,
            charge_exp: 1.3,
            switch_fun,
        };
        let with = |tess: Vec<crate::Tessera>| PcmConfig {
            cavity: Some(tess),
            ..PcmConfig::water()
        };
        let base = with(vec![t(1.0)]);
        assert!(base.same_model(&with(vec![t(1.0)])));
        assert!(!base.same_model(&with(vec![t(2.0)])));
        let mut moved = t(1.0);
        moved.sphere_radius = 2.5;
        assert!(!base.same_model(&with(vec![moved])));
        let mut tilted = t(1.0);
        tilted.normal = [0.0, 1.0, 0.0];
        assert!(!base.same_model(&with(vec![tilted])));
    }
}
