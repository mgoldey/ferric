//! The NPZ encoding, its checksum, and the atomic write.

use super::identity::{BuildStamp, Fnv, ScfIdentity};
use super::{Checkpoint, CheckpointError, FinalState, OrbitalState, FORMAT_VERSION};
use crate::incore_jk::{EriMode, EriRoute};
use crate::result::{
    ConvergenceReport, DfJkRoute, DiisFallback, GradientVetoes, NonAufbauRefusals, ScfExit, Spin,
};
use crate::rsh_lr::RshLrRecord;
use ferric_core::memory::{choices::Choice, BudgetResolution, BudgetSource};
use ferric_integrals::operator::{Operator, OperatorKind};
use ndarray::{arr1, Array1, Array2, ArrayD, Ix1, Ix2, IxDyn};
use ndarray_npy::{NpzReader, NpzWriter};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Cursor, Seek, Write};
use std::path::Path;

const VERSION_MEMBER: &str = "format_version";
const CHECKSUM_MEMBER: &str = "checksum";
const META_MEMBER: &str = "meta";
const HASH_DOMAIN: &[u8] = b"ferric-scf-checkpoint\0";

pub(super) use ferric_core::atomic_write::WriteStage;

/// Stored as bit patterns because a `ConvergenceReport` may
/// legitimately hold an infinity (`dp_rms` before a second density exists) and
/// JSON numbers cannot.
mod float_bits {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&format!("{:016x}", v.to_bits()))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        let text = String::deserialize(d)?;
        u64::from_str_radix(&text, 16)
            .map(f64::from_bits)
            .map_err(serde::de::Error::custom)
    }
}

mod opt_float_bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        v.map(|x| format!("{:016x}", x.to_bits())).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        Option::<String>::deserialize(d)?
            .map(|t| u64::from_str_radix(&t, 16).map(f64::from_bits))
            .transpose()
            .map_err(serde::de::Error::custom)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct VetoesMeta {
    count: usize,
    last_iteration: usize,
    #[serde(with = "float_bits")]
    last_orbital_gradient: f64,
    #[serde(with = "float_bits")]
    bound: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FallbackMeta {
    iteration: usize,
    #[serde(with = "float_bits")]
    err_max: f64,
    #[serde(with = "float_bits")]
    bound: f64,
    flavor: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RefusalsMeta {
    count: usize,
    last_iteration: usize,
    #[serde(with = "float_bits")]
    last_energy_drop: f64,
    #[serde(with = "float_bits")]
    tol: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConvergenceMeta {
    iteration: usize,
    #[serde(with = "float_bits")]
    de: f64,
    #[serde(with = "float_bits")]
    dp_rms: f64,
    #[serde(with = "float_bits")]
    dp_max: f64,
    #[serde(with = "float_bits")]
    err_max: f64,
    #[serde(with = "float_bits")]
    energy_conv: f64,
    #[serde(with = "float_bits")]
    density_conv: f64,
    /// `RhfConfig::density_max_conv`, infinite when off. Absent in checkpoints
    /// written before the field existed, whose gate was `10 × density_conv`.
    #[serde(default, with = "opt_float_bits")]
    density_max_conv: Option<f64>,
    #[serde(with = "opt_float_bits")]
    de_noise_floor: Option<f64>,
    diis_fallback: Option<FallbackMeta>,
    gradient_vetoes: Option<VetoesMeta>,
    /// Absent when no exit was refused, as in checkpoints written before the
    /// field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    non_aufbau_refusals: Option<RefusalsMeta>,
    /// Absent in checkpoints written before the field existed.
    #[serde(default, with = "opt_float_bits")]
    one_step_energy_drop: Option<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OperatorMeta {
    kind: String,
    omega: f64,
    distance: f64,
    composite: bool,
    components: Vec<(f64, String, f64)>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RouteMeta {
    j_aux: Option<String>,
    k_aux: Option<String>,
    rsh_k: Option<(String, f64)>,
    op: OperatorMeta,
    budget_bytes: usize,
    /// `"f32"` / `"f64"`. Absent in a checkpoint written before the field
    /// existed, whose RI-J tensor was f64.
    #[serde(default = "f64_spelling")]
    ri_j_precision: String,
    /// Absent in checkpoints written before the field existed: those SCFs
    /// stored the f64 tensor.
    #[serde(default = "default_ri_k_precision")]
    ri_k_precision: String,
    /// Absent in checkpoints written before the field existed: those SCFs
    /// fitted both halves of a range-separated exchange.
    #[serde(default)]
    rsh_sr_exact: bool,
    /// Absent when 0, as in checkpoints written before the field existed:
    /// their gradients are the unscreened ones.
    #[serde(default, skip_serializing_if = "is_zero")]
    j_pair_thresh: f64,
    /// The fitting bases the labels above name that are not bundled
    /// ([`crate::FitBasis::is_bundled`]), stored exactly so the checkpoint
    /// does not depend on the process that wrote it. Omitted when every fit
    /// is bundled, so such a checkpoint reads as before the field existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) custom_aux: Vec<FitBasisMeta>,
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

/// A caller-built fitting basis, bit for bit (floats as bit patterns).
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FitBasisMeta {
    name: String,
    /// `(Z, shells, ECP)` in ascending `Z`.
    elements: Vec<(i32, Vec<ShellMeta>, Option<EcpMeta>)>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShellMeta {
    l: i32,
    pure: bool,
    exponents: Vec<u64>,
    coefficients: Vec<u64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EcpMeta {
    n_core: i32,
    /// `(l, [(coef, r_exp, gexp)])` per channel.
    channels: Vec<(i32, Vec<(u64, i32, u64)>)>,
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn floats(v: &[u64]) -> Vec<f64> {
    v.iter().map(|&b| f64::from_bits(b)).collect()
}

fn fit_basis_to_meta(fit: &crate::FitBasis) -> FitBasisMeta {
    use ferric_core::basis::BasisSet;
    let set: &BasisSet = fit.set();
    let mut zs: Vec<i32> = set.shells.keys().chain(set.ecps.keys()).copied().collect();
    zs.sort_unstable();
    zs.dedup();
    let elements = zs
        .into_iter()
        .map(|z| {
            let shells = set
                .for_element(z)
                .unwrap_or(&[])
                .iter()
                .map(|sh| ShellMeta {
                    l: sh.l,
                    pure: sh.pure,
                    exponents: bits(&sh.exponents),
                    coefficients: bits(&sh.coefficients),
                })
                .collect();
            let ecp = set.ecp_for_element(z).map(|e| EcpMeta {
                n_core: e.n_core,
                channels: e
                    .shells
                    .iter()
                    .map(|ch| {
                        let terms = ch
                            .terms
                            .iter()
                            .map(|t| (t.coef.to_bits(), t.r_exp, t.gexp.to_bits()))
                            .collect();
                        (ch.angular_momentum, terms)
                    })
                    .collect(),
            });
            (z, shells, ecp)
        })
        .collect();
    FitBasisMeta {
        name: set.name.clone(),
        elements,
    }
}

fn fit_basis_from_meta(meta: FitBasisMeta) -> crate::FitBasis {
    use ferric_core::basis::{BasisSet, Shell};
    use ferric_core::ecp::{EcpDef, EcpShell, EcpTerm};
    let mut set = BasisSet {
        name: meta.name,
        shells: Default::default(),
        ecps: Default::default(),
    };
    for (z, shells, ecp) in meta.elements {
        if !shells.is_empty() {
            let shells = shells
                .into_iter()
                .map(|sh| Shell {
                    l: sh.l,
                    pure: sh.pure,
                    exponents: floats(&sh.exponents),
                    coefficients: floats(&sh.coefficients),
                })
                .collect();
            set.shells.insert(z, shells);
        }
        if let Some(e) = ecp {
            let shells = e
                .channels
                .into_iter()
                .map(|(l, terms)| EcpShell {
                    angular_momentum: l,
                    terms: terms
                        .into_iter()
                        .map(|(c, r, g)| EcpTerm {
                            coef: f64::from_bits(c),
                            r_exp: r,
                            gexp: f64::from_bits(g),
                        })
                        .collect(),
                })
                .collect();
            set.ecps.insert(
                z,
                EcpDef {
                    n_core: e.n_core,
                    shells,
                },
            );
        }
    }
    crate::FitBasis::new(set)
}

/// The fitting basis a route label names: an embedded custom set whose
/// content still has that label, else the bundled set of that name.
fn fit_basis_from_label(
    label: String,
    custom: &[crate::FitBasis],
) -> Result<crate::FitBasis, CheckpointError> {
    if let Some(fit) = custom.iter().find(|f| f.label() == label) {
        return Ok(fit.clone());
    }
    crate::FitBasis::bundled(&label).map_err(|e| {
        CheckpointError::Format(format!(
            "route aux basis {label:?} is neither embedded nor bundled: {e}"
        ))
    })
}

fn f64_spelling() -> String {
    crate::df_j::RiJPrecision::F64.as_str().to_string()
}

fn default_ri_k_precision() -> String {
    "f64".to_string()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FinalMeta {
    energy: f64,
    one_electron_energy: f64,
    nuclear_repulsion: f64,
    df_jk: Option<RouteMeta>,
    /// The variant name (`"Converged"`, ...).
    exit: ScfExit,
    converged: bool,
    iterations: usize,
    computed_quartets: usize,
    convergence: Option<ConvergenceMeta>,
    precision_summary: String,
    precision_detail: String,
    /// Absent in checkpoints written before the field existed.
    #[serde(default)]
    precision_json: Option<String>,
    /// Absent in checkpoints written before the field existed.
    #[serde(default)]
    eri_route: Option<EriRouteMeta>,
    /// Read only: the exchange builder a development build between v0.1.0rc15
    /// and the next release took with `k_builder` unset (`"link"`). It enters
    /// the identity ([`ScfIdentity::name_defaulted_link`]) and is not written.
    #[serde(default, skip_serializing)]
    k_builder_route: Option<String>,
    /// Absent in checkpoints written before the field existed.
    #[serde(default)]
    writer_threads: Option<usize>,
    /// Absent in checkpoints written before the field existed, and not
    /// written on the default route (`None`), so such a file is the one a
    /// build from before the field wrote and reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rsh_lr: Option<RshLrRecord>,
    /// Absent in checkpoints written before the field existed, and not
    /// written when the solve recorded no choice.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    run_choices: Vec<ChoiceMeta>,
    not_stored: Vec<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChoiceMeta {
    site: String,
    chosen: String,
    budget_bytes: usize,
    /// `BudgetSource::label`.
    budget_source: String,
    narrowed: Option<String>,
    /// Absent in checkpoints written before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fitted: Option<String>,
    changed: Option<String>,
}

fn choice_to_meta(c: &Choice) -> ChoiceMeta {
    let Choice {
        site,
        chosen,
        budget,
        narrowed,
        fitted,
        changed,
    } = c;
    ChoiceMeta {
        site: site.to_string(),
        chosen: chosen.clone(),
        budget_bytes: budget.bytes,
        budget_source: budget.source.label().to_string(),
        narrowed: narrowed.clone(),
        fitted: fitted.clone(),
        changed: changed.clone(),
    }
}

fn choice_from_meta(m: ChoiceMeta) -> Result<Choice, CheckpointError> {
    let source = BudgetSource::from_label(&m.budget_source).ok_or_else(|| {
        CheckpointError::Format(format!(
            "run_choices: unknown budget source {:?}",
            m.budget_source
        ))
    })?;
    Ok(Choice {
        site: m.site.into(),
        chosen: m.chosen,
        budget: BudgetResolution {
            bytes: m.budget_bytes,
            source,
        },
        narrowed: m.narrowed,
        fitted: m.fitted,
        changed: m.changed,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EriRouteMeta {
    nbasis: usize,
    bytes: usize,
    quartets: usize,
    #[serde(with = "float_bits")]
    build_seconds: f64,
    mode: String,
}

fn eri_route_to_meta(r: &EriRoute) -> EriRouteMeta {
    let EriRoute {
        nbasis,
        bytes,
        quartets,
        build_seconds,
        mode,
    } = r;
    EriRouteMeta {
        nbasis: *nbasis,
        bytes: *bytes,
        quartets: *quartets,
        build_seconds: *build_seconds,
        mode: mode.as_str().to_string(),
    }
}

/// Whether the file's solve ran LinK with `k_builder` unset.
fn defaulted_to_link(meta: &FinalMeta) -> Result<bool, CheckpointError> {
    use crate::options::KBuilderKind;
    let kind = KBuilderKind::parse_opt(meta.k_builder_route.as_deref())
        .map_err(|e| CheckpointError::Format(format!("k_builder_route: {e}")))?;
    Ok(kind == Some(KBuilderKind::Link))
}

fn eri_route_from_meta(m: EriRouteMeta) -> Result<EriRoute, CheckpointError> {
    Ok(EriRoute {
        nbasis: m.nbasis,
        bytes: m.bytes,
        quartets: m.quartets,
        build_seconds: m.build_seconds,
        mode: EriMode::parse_config_str(&m.mode).map_err(CheckpointError::Format)?,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Meta {
    build: BuildStamp,
    identity: ScfIdentity,
    spin: Spin,
    iteration: usize,
    final_state: Option<FinalMeta>,
}

fn kind_name(kind: OperatorKind) -> &'static str {
    match kind {
        OperatorKind::Coulomb => "Coulomb",
        OperatorKind::ErfCoulomb => "ErfCoulomb",
        OperatorKind::ErfcCoulomb => "ErfcCoulomb",
        OperatorKind::Terfc => "Terfc",
        OperatorKind::Terf => "Terf",
        OperatorKind::Yukawa => "Yukawa",
        OperatorKind::SlaterGeminal => "SlaterGeminal",
        OperatorKind::Cgtg => "Cgtg",
        OperatorKind::CgtgCoulomb => "CgtgCoulomb",
        OperatorKind::Delcgtg2 => "Delcgtg2",
    }
}

fn kind_from_name(name: &str) -> Result<OperatorKind, CheckpointError> {
    Ok(match name {
        "Coulomb" => OperatorKind::Coulomb,
        "ErfCoulomb" => OperatorKind::ErfCoulomb,
        "ErfcCoulomb" => OperatorKind::ErfcCoulomb,
        "Terfc" => OperatorKind::Terfc,
        "Terf" => OperatorKind::Terf,
        "Yukawa" => OperatorKind::Yukawa,
        "SlaterGeminal" => OperatorKind::SlaterGeminal,
        "Cgtg" => OperatorKind::Cgtg,
        "CgtgCoulomb" => OperatorKind::CgtgCoulomb,
        "Delcgtg2" => OperatorKind::Delcgtg2,
        other => {
            return Err(CheckpointError::Format(format!(
                "unknown operator kind {other:?}"
            )))
        }
    })
}

fn operator_to_meta(op: &Operator) -> OperatorMeta {
    OperatorMeta {
        kind: kind_name(op.kind).to_string(),
        omega: op.omega,
        distance: op.distance,
        composite: op.is_composite(),
        components: op
            .components()
            .map(|(c, k, w)| (c, kind_name(k).to_string(), w))
            .collect(),
    }
}

fn operator_from_meta(meta: OperatorMeta) -> Result<Operator, CheckpointError> {
    let kind = kind_from_name(&meta.kind)?;
    let mut op = if meta.composite {
        let components = meta
            .components
            .iter()
            .map(|(c, k, w)| Ok((*c, kind_from_name(k)?, *w)))
            .collect::<Result<Vec<_>, CheckpointError>>()?;
        Operator::composite(&components)
    } else {
        Operator::primitive(kind, meta.omega, meta.distance)
    };
    op.kind = kind;
    op.omega = meta.omega;
    op.distance = meta.distance;
    Ok(op)
}

/// A route's fits as the labels the meta stores, collecting each set that is
/// not bundled once (in first-use order) for [`RouteMeta::custom_aux`].
#[derive(Default)]
struct AuxLabels {
    custom: Vec<FitBasisMeta>,
    seen: Vec<String>,
}

impl AuxLabels {
    fn label(&mut self, fit: &crate::FitBasis) -> String {
        let l = fit.label().to_string();
        if !fit.is_bundled() && !self.seen.contains(&l) {
            self.seen.push(l.clone());
            self.custom.push(fit_basis_to_meta(fit));
        }
        l
    }
}

pub(super) fn route_to_meta(route: &DfJkRoute) -> RouteMeta {
    let DfJkRoute {
        j_aux,
        k_aux,
        rsh_k,
        op,
        budget_bytes,
        ri_j_precision,
        ri_k_precision,
        rsh_sr_exact,
        j_pair_thresh,
    } = route;
    let mut aux = AuxLabels::default();
    let j_aux = j_aux.as_ref().map(|f| aux.label(f));
    let k_aux = k_aux.as_ref().map(|f| aux.label(f));
    let rsh_k = rsh_k.as_ref().map(|(f, w)| (aux.label(f), *w));
    RouteMeta {
        j_aux,
        k_aux,
        rsh_k,
        op: operator_to_meta(op),
        budget_bytes: *budget_bytes,
        ri_j_precision: ri_j_precision.as_str().to_string(),
        ri_k_precision: ri_k_precision.as_str().to_string(),
        rsh_sr_exact: *rsh_sr_exact,
        j_pair_thresh: *j_pair_thresh,
        custom_aux: aux.custom,
    }
}

/// The stored labels back as fits: a set the file embeds, else a bundled one.
struct AuxSets(Vec<crate::FitBasis>);

impl AuxSets {
    fn fit(&self, label: Option<String>) -> Result<Option<crate::FitBasis>, CheckpointError> {
        label.map(|l| fit_basis_from_label(l, &self.0)).transpose()
    }

    fn rsh(
        &self,
        pair: Option<(String, f64)>,
    ) -> Result<Option<(crate::FitBasis, f64)>, CheckpointError> {
        pair.map(|(l, w)| fit_basis_from_label(l, &self.0).map(|f| (f, w)))
            .transpose()
    }

    /// `(j_aux, k_aux, rsh_k)` of a stored route.
    #[allow(clippy::type_complexity)]
    fn route_fits(
        &self,
        meta: (Option<String>, Option<String>, Option<(String, f64)>),
    ) -> Result<
        (
            Option<crate::FitBasis>,
            Option<crate::FitBasis>,
            Option<(crate::FitBasis, f64)>,
        ),
        CheckpointError,
    > {
        Ok((self.fit(meta.0)?, self.fit(meta.1)?, self.rsh(meta.2)?))
    }
}

fn precision_err(e: impl std::fmt::Display) -> CheckpointError {
    CheckpointError::Format(e.to_string())
}

pub(super) fn route_from_meta(meta: RouteMeta) -> Result<DfJkRoute, CheckpointError> {
    let sets = AuxSets(
        meta.custom_aux
            .into_iter()
            .map(fit_basis_from_meta)
            .collect(),
    );
    let (j_aux, k_aux, rsh_k) = sets.route_fits((meta.j_aux, meta.k_aux, meta.rsh_k))?;
    Ok(DfJkRoute {
        j_aux,
        k_aux,
        rsh_k,
        op: operator_from_meta(meta.op)?,
        budget_bytes: meta.budget_bytes,
        ri_j_precision: crate::df_j::RiJPrecision::parse_config_str(&meta.ri_j_precision)
            .map_err(precision_err)?,
        ri_k_precision: crate::df_k::RiKPrecision::parse_config_str(&meta.ri_k_precision)
            .map_err(precision_err)?,
        rsh_sr_exact: meta.rsh_sr_exact,
        j_pair_thresh: meta.j_pair_thresh,
    })
}

fn convergence_to_meta(report: &ConvergenceReport) -> ConvergenceMeta {
    let ConvergenceReport {
        iteration,
        de,
        dp_rms,
        dp_max,
        err_max,
        energy_conv,
        density_conv,
        density_max_conv,
        de_noise_floor,
        diis_fallback,
        gradient_vetoes,
        non_aufbau_refusals,
        one_step_energy_drop,
    } = *report;
    ConvergenceMeta {
        iteration,
        de,
        dp_rms,
        dp_max,
        err_max,
        energy_conv,
        density_conv,
        density_max_conv: Some(density_max_conv.unwrap_or(f64::INFINITY)),
        de_noise_floor,
        diis_fallback: diis_fallback.map(|f| {
            let DiisFallback {
                iteration,
                err_max,
                bound,
                flavor,
            } = f;
            FallbackMeta {
                iteration,
                err_max,
                bound,
                flavor: flavor.to_string(),
            }
        }),
        gradient_vetoes: gradient_vetoes.map(|v| {
            let GradientVetoes {
                count,
                last_iteration,
                last_orbital_gradient,
                bound,
            } = v;
            VetoesMeta {
                count,
                last_iteration,
                last_orbital_gradient,
                bound,
            }
        }),
        non_aufbau_refusals: non_aufbau_refusals.map(|v| {
            let NonAufbauRefusals {
                count,
                last_iteration,
                last_energy_drop,
                tol,
            } = v;
            RefusalsMeta {
                count,
                last_iteration,
                last_energy_drop,
                tol,
            }
        }),
        one_step_energy_drop,
    }
}

/// `DiisFallback::flavor` is `&'static str`, set in one place in `rhf.rs`.
fn fallback_flavor(name: &str) -> Result<&'static str, CheckpointError> {
    match name {
        "ADIIS" => Ok("ADIIS"),
        "EDIIS" => Ok("EDIIS"),
        other => Err(CheckpointError::Format(format!(
            "unknown DIIS fallback flavor {other:?}"
        ))),
    }
}

/// The stored `density_max_conv`: absent in a checkpoint that predates the
/// field (its gate was `10 × density_conv`), infinite when the gate was off.
fn density_max_conv_from_meta(stored: Option<f64>, density_conv: f64) -> Option<f64> {
    let m = stored.unwrap_or(10.0 * density_conv);
    m.is_finite().then_some(m)
}

fn convergence_from_meta(meta: ConvergenceMeta) -> Result<ConvergenceReport, CheckpointError> {
    let diis_fallback = meta
        .diis_fallback
        .map(|f| {
            Ok::<_, CheckpointError>(DiisFallback {
                iteration: f.iteration,
                err_max: f.err_max,
                bound: f.bound,
                flavor: fallback_flavor(&f.flavor)?,
            })
        })
        .transpose()?;
    Ok(ConvergenceReport {
        iteration: meta.iteration,
        de: meta.de,
        dp_rms: meta.dp_rms,
        dp_max: meta.dp_max,
        err_max: meta.err_max,
        energy_conv: meta.energy_conv,
        density_conv: meta.density_conv,
        density_max_conv: density_max_conv_from_meta(meta.density_max_conv, meta.density_conv),
        de_noise_floor: meta.de_noise_floor,
        diis_fallback,
        gradient_vetoes: meta.gradient_vetoes.map(|v| GradientVetoes {
            count: v.count,
            last_iteration: v.last_iteration,
            last_orbital_gradient: v.last_orbital_gradient,
            bound: v.bound,
        }),
        non_aufbau_refusals: meta.non_aufbau_refusals.map(|v| NonAufbauRefusals {
            count: v.count,
            last_iteration: v.last_iteration,
            last_energy_drop: v.last_energy_drop,
            tol: v.tol,
        }),
        one_step_energy_drop: meta.one_step_energy_drop,
    })
}

fn final_to_meta(state: &FinalState) -> FinalMeta {
    FinalMeta {
        energy: state.energy,
        one_electron_energy: state.one_electron_energy,
        nuclear_repulsion: state.nuclear_repulsion,
        df_jk: state.df_jk.as_ref().map(route_to_meta),
        exit: state.exit,
        converged: state.converged,
        iterations: state.iterations,
        computed_quartets: state.computed_quartets,
        convergence: state.convergence.as_ref().map(convergence_to_meta),
        precision_summary: state.precision_summary.clone(),
        precision_detail: state.precision_detail.clone(),
        precision_json: state.precision_json.clone(),
        eri_route: state.eri_route.as_ref().map(eri_route_to_meta),
        k_builder_route: None,
        writer_threads: state.writer_threads,
        rsh_lr: state.rsh_lr,
        run_choices: state.run_choices.iter().map(choice_to_meta).collect(),
        not_stored: state.not_stored.clone(),
    }
}

/// An array with the layout the file will reproduce: C or F order kept, anything
/// else (a reversed axis, a stride gap) rewritten to C order. The NPY header can
/// only express those two, and the checksum covers which one it is.
fn stored_layout<D: ndarray::Dimension>(a: &ndarray::Array<f64, D>) -> ArrayD<f64> {
    let dynamic = a.view().into_dyn();
    let contiguous = dynamic.is_standard_layout() || dynamic.t().is_standard_layout();
    if contiguous {
        dynamic.to_owned()
    } else {
        let values: Vec<f64> = dynamic.iter().copied().collect();
        ArrayD::from_shape_vec(IxDyn(dynamic.shape()), values)
            .expect("the shape came from the same array")
    }
}

pub(super) fn encode_arrays(ck: &Checkpoint) -> BTreeMap<String, ArrayD<f64>> {
    let o = &ck.orbitals;
    let mut out = BTreeMap::new();
    let mut put2 = |name: &str, a: &Array2<f64>| {
        out.insert(name.to_string(), stored_layout(a));
    };
    put2("density_total", &o.density_total);
    put2("density_alpha", &o.density_alpha);
    put2("mos_alpha", &o.mos_alpha);
    if let Some(a) = &o.density_beta {
        put2("density_beta", a);
    }
    if let Some(a) = &o.mos_beta {
        put2("mos_beta", a);
    }
    if let Some(state) = &ck.final_state {
        put2("fock_alpha", &state.fock_alpha);
        if let Some(a) = &state.fock_beta {
            put2("fock_beta", a);
        }
        if let Some((a, b)) = &state.rohf_spin_focks {
            put2("rohf_spin_fock_alpha", a);
            put2("rohf_spin_fock_beta", b);
        }
    }
    let mut put1 = |name: &str, v: &[f64]| {
        out.insert(name.to_string(), Array1::from(v.to_vec()).into_dyn());
    };
    put1("eps_alpha", &o.eps_alpha);
    if let Some(v) = &o.eps_beta {
        put1("eps_beta", v);
    }
    out
}

pub(super) fn encode_meta(ck: &Checkpoint) -> Result<Vec<u8>, CheckpointError> {
    let meta = Meta {
        build: ck.build.clone(),
        identity: ck.identity.clone(),
        spin: ck.orbitals.spin,
        iteration: ck.iteration,
        final_state: ck.final_state.as_ref().map(final_to_meta),
    };
    serde_json::to_vec(&meta).map_err(|e| CheckpointError::Format(e.to_string()))
}

/// See the module docs of `checkpoint` for the definition, which the Python test
/// recomputes independently.
pub(super) fn checksum(version: u64, meta: &[u8], arrays: &BTreeMap<String, ArrayD<f64>>) -> u64 {
    let mut h = Fnv::new();
    h.update(HASH_DOMAIN);
    h.update(&version.to_le_bytes());
    h.update(&(meta.len() as u64).to_le_bytes());
    h.update(meta);
    for (name, a) in arrays {
        h.update(&(name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(&(a.ndim() as u64).to_le_bytes());
        for &d in a.shape() {
            h.update(&(d as u64).to_le_bytes());
        }
        h.update(&[u8::from(!a.is_standard_layout())]);
        let values = a
            .as_slice_memory_order()
            .expect("stored_layout and the NPY reader produce contiguous arrays");
        for v in values {
            h.update(&v.to_le_bytes());
        }
    }
    h.0
}

/// The members of one NPZ, in the form both directions share.
pub(super) struct Members {
    pub(super) version: u64,
    pub(super) checksum: u64,
    pub(super) meta: Vec<u8>,
    pub(super) arrays: BTreeMap<String, ArrayD<f64>>,
}

fn npz_error<E: std::fmt::Display>(e: E) -> CheckpointError {
    CheckpointError::Format(e.to_string())
}

pub(super) fn write_members<W: Write + Seek>(
    writer: W,
    members: &Members,
) -> Result<W, CheckpointError> {
    let mut npz = NpzWriter::new(writer);
    npz.add_array(VERSION_MEMBER, &arr1(&[members.version]))
        .map_err(npz_error)?;
    npz.add_array(CHECKSUM_MEMBER, &arr1(&[members.checksum]))
        .map_err(npz_error)?;
    npz.add_array(META_MEMBER, &Array1::from(members.meta.clone()))
        .map_err(npz_error)?;
    for (name, a) in &members.arrays {
        npz.add_array(name.as_str(), a).map_err(npz_error)?;
    }
    npz.finish().map_err(npz_error)
}

fn io_error(path: &Path, what: &str, e: &io::Error) -> CheckpointError {
    CheckpointError::Io {
        path: path.display().to_string(),
        detail: format!("{what}: {e}"),
    }
}

/// Anything that lands at `path` goes through here: the shared atomic write
/// ([`ferric_core::atomic_write`]).
pub(super) fn write_atomic(
    path: &Path,
    members: &Members,
    observer: &mut dyn FnMut(WriteStage),
) -> Result<(), CheckpointError> {
    use ferric_core::atomic_write::{write_atomic_observed, AtomicWriteError};
    write_atomic_observed(path, observer, |sink| {
        write_members(sink, members).map(drop)
    })
    .map_err(|e| match e {
        AtomicWriteError::Io { path, detail } => CheckpointError::Io { path, detail },
        AtomicWriteError::Content(e) => e,
    })
}

pub(super) fn write(
    ck: &Checkpoint,
    path: &Path,
    observer: &mut dyn FnMut(WriteStage),
) -> Result<u64, CheckpointError> {
    ck.validate()?;
    let arrays = encode_arrays(ck);
    let meta = encode_meta(ck)?;
    let hash = checksum(FORMAT_VERSION, &meta, &arrays);
    let members = Members {
        version: FORMAT_VERSION,
        checksum: hash,
        meta,
        arrays,
    };
    write_atomic(path, &members, observer)?;
    Ok(hash)
}

fn read_scalar_u64<R: io::Read + Seek>(
    npz: &mut NpzReader<R>,
    name: &str,
) -> Result<u64, CheckpointError> {
    let a: Array1<u64> = npz
        .by_name(name)
        .map_err(|e| CheckpointError::Format(format!("member {name}: {e}")))?;
    match a.as_slice() {
        Some([v]) => Ok(*v),
        _ => Err(CheckpointError::Format(format!(
            "member {name} must hold exactly one value"
        ))),
    }
}

/// `(bytes per element, shape)` from an NPY header in exactly the form this
/// format's writer emits. Anything else is refused rather than interpreted: the
/// real parser accepts more spellings than this one, and a spelling only it
/// understood could carry a shape that this check never saw.
fn parse_npy_header(header: &str) -> Option<(u64, Vec<u64>)> {
    let rest = header.strip_prefix("{'descr': '")?;
    let (descr, rest) = rest.split_once("', 'fortran_order': ")?;
    let element_bytes = match descr {
        "<f8" | "<u8" => 8,
        "|u1" => 1,
        _ => return None,
    };
    let rest = rest
        .strip_prefix("False, 'shape': (")
        .or_else(|| rest.strip_prefix("True, 'shape': ("))?;
    let (dims, tail) = rest.split_once(")}")?;
    if !tail.trim_end_matches('\n').trim_end_matches(' ').is_empty() {
        return None;
    }
    let shape = dims
        .split(',')
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(|d| {
            d.bytes()
                .all(|b| b.is_ascii_digit())
                .then(|| d.parse().ok())?
        })
        .collect::<Option<Vec<u64>>>()?;
    Some((element_bytes, shape))
}

/// The bytes a member's header says its data occupies; `None` on overflow.
fn npy_data_bytes(element_bytes: u64, shape: &[u64]) -> Option<u64> {
    shape
        .iter()
        .try_fold(element_bytes, |total, &d| total.checked_mul(d))
}

/// Check one member's header against its zip size before anything allocates from
/// that header. The NPY reader sizes its buffer from the shape alone, so a 517-byte
/// file claiming 2^63 bytes aborts the process, which no `Result` can report.
fn check_member<R: std::io::Read>(
    member: &mut zip::read::ZipFile<'_, R>,
    file_len: u64,
) -> Result<(), CheckpointError> {
    use std::io::Read as _;
    let name = match member.name() {
        Ok(name) => name.into_owned(),
        Err(e) => return Err(CheckpointError::Format(format!("a member's name: {e}"))),
    };
    let bad = |why: &str| CheckpointError::Format(format!("member {name}: {why}"));
    if member.compression() != zip::CompressionMethod::Stored {
        return Err(bad(
            "is compressed; this format stores members uncompressed",
        ));
    }
    let size = member.size();
    if size > file_len {
        return Err(bad("claims to be larger than the file"));
    }
    let mut preamble = [0_u8; 10];
    member
        .read_exact(&mut preamble)
        .map_err(|_| bad("is too short to be an NPY array"))?;
    if preamble[..8] != *b"\x93NUMPY\x01\x00" {
        return Err(bad("is not an NPY 1.0 array"));
    }
    let header_len = u64::from(u16::from_le_bytes([preamble[8], preamble[9]]));
    let mut header = vec![0_u8; header_len as usize];
    member
        .read_exact(&mut header)
        .map_err(|_| bad("has a truncated NPY header"))?;
    let (element_bytes, shape) = std::str::from_utf8(&header)
        .ok()
        .and_then(parse_npy_header)
        .ok_or_else(|| bad("has an NPY header this format does not write"))?;
    let expected = npy_data_bytes(element_bytes, &shape)
        .and_then(|data| data.checked_add(10 + header_len))
        .ok_or_else(|| bad("has a shape that overflows"))?;
    if expected != size {
        return Err(bad(&format!(
            "header shape {shape:?} needs {expected} bytes but the member holds {size}"
        )));
    }
    Ok(())
}

fn check_all_members(bytes: &[u8]) -> Result<(), CheckpointError> {
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(npz_error)?;
    for i in 0..zip.len() {
        let mut member = zip.by_index(i).map_err(npz_error)?;
        check_member(&mut member, bytes.len() as u64)?;
    }
    Ok(())
}

/// Version first, so that a future format reports its version rather than
/// whatever else about it this build cannot parse.
fn read_members(bytes: Vec<u8>) -> Result<Members, CheckpointError> {
    check_all_members(&bytes)?;
    let mut npz = NpzReader::new(Cursor::new(bytes)).map_err(npz_error)?;
    let version = read_scalar_u64(&mut npz, VERSION_MEMBER)?;
    if version != FORMAT_VERSION {
        return Err(CheckpointError::Version { found: version });
    }
    let checksum = read_scalar_u64(&mut npz, CHECKSUM_MEMBER)?;
    let meta: Array1<u8> = npz
        .by_name(META_MEMBER)
        .map_err(|e| CheckpointError::Format(format!("member {META_MEMBER}: {e}")))?;
    let mut arrays = BTreeMap::new();
    for name in npz.names().map_err(npz_error)? {
        if matches!(
            name.as_str(),
            VERSION_MEMBER | CHECKSUM_MEMBER | META_MEMBER
        ) {
            continue;
        }
        let a: ArrayD<f64> = npz
            .by_name(&name)
            .map_err(|e| CheckpointError::Format(format!("member {name}: {e}")))?;
        arrays.insert(name, a);
    }
    Ok(Members {
        version,
        checksum,
        meta: meta.to_vec(),
        arrays,
    })
}

fn take2(
    arrays: &mut BTreeMap<String, ArrayD<f64>>,
    name: &str,
) -> Result<Option<Array2<f64>>, CheckpointError> {
    arrays
        .remove(name)
        .map(|a| {
            a.into_dimensionality::<Ix2>()
                .map_err(|_| CheckpointError::Shape {
                    array: name.to_string(),
                    expected: "two dimensions".to_string(),
                    found: "another rank".to_string(),
                })
        })
        .transpose()
}

fn take1(
    arrays: &mut BTreeMap<String, ArrayD<f64>>,
    name: &str,
) -> Result<Option<Vec<f64>>, CheckpointError> {
    arrays
        .remove(name)
        .map(|a| {
            a.into_dimensionality::<Ix1>()
                .map(|v| v.to_vec())
                .map_err(|_| CheckpointError::Shape {
                    array: name.to_string(),
                    expected: "one dimension".to_string(),
                    found: "another rank".to_string(),
                })
        })
        .transpose()
}

fn required<T>(value: Option<T>, name: &str) -> Result<T, CheckpointError> {
    value.ok_or_else(|| CheckpointError::Format(format!("member {name} is missing")))
}

fn decode_final(
    meta: FinalMeta,
    arrays: &mut BTreeMap<String, ArrayD<f64>>,
) -> Result<FinalState, CheckpointError> {
    let spin_focks = (
        take2(arrays, "rohf_spin_fock_alpha")?,
        take2(arrays, "rohf_spin_fock_beta")?,
    );
    let rohf_spin_focks = match spin_focks {
        (Some(a), Some(b)) => Some((a, b)),
        (None, None) => None,
        _ => {
            return Err(CheckpointError::Format(
                "rohf_spin_fock_alpha and rohf_spin_fock_beta must come together".to_string(),
            ))
        }
    };
    Ok(FinalState {
        energy: meta.energy,
        one_electron_energy: meta.one_electron_energy,
        nuclear_repulsion: meta.nuclear_repulsion,
        fock_alpha: required(take2(arrays, "fock_alpha")?, "fock_alpha")?,
        fock_beta: take2(arrays, "fock_beta")?,
        rohf_spin_focks,
        df_jk: meta.df_jk.map(route_from_meta).transpose()?,
        exit: meta.exit,
        converged: meta.converged,
        iterations: meta.iterations,
        computed_quartets: meta.computed_quartets,
        convergence: meta.convergence.map(convergence_from_meta).transpose()?,
        precision_summary: meta.precision_summary,
        precision_detail: meta.precision_detail,
        precision_json: meta.precision_json,
        eri_route: meta.eri_route.map(eri_route_from_meta).transpose()?,
        writer_threads: meta.writer_threads,
        rsh_lr: meta.rsh_lr,
        run_choices: meta
            .run_choices
            .into_iter()
            .map(choice_from_meta)
            .collect::<Result<_, _>>()?,
        not_stored: meta.not_stored,
    })
}

fn decode(members: Members) -> Result<Checkpoint, CheckpointError> {
    let Members {
        checksum: stored,
        meta,
        mut arrays,
        ..
    } = members;
    let meta: Meta =
        serde_json::from_slice(&meta).map_err(|e| CheckpointError::Format(format!("meta: {e}")))?;
    let a = &mut arrays;
    let orbitals = OrbitalState {
        spin: meta.spin,
        density_total: required(take2(a, "density_total")?, "density_total")?,
        density_alpha: required(take2(a, "density_alpha")?, "density_alpha")?,
        density_beta: take2(a, "density_beta")?,
        mos_alpha: required(take2(a, "mos_alpha")?, "mos_alpha")?,
        mos_beta: take2(a, "mos_beta")?,
        eps_alpha: required(take1(a, "eps_alpha")?, "eps_alpha")?,
        eps_beta: take1(a, "eps_beta")?,
    };
    let mut identity = meta.identity;
    let link_ran = meta.final_state.as_ref().map(defaulted_to_link);
    identity.name_defaulted_link(link_ran.transpose()?.unwrap_or(false));
    let final_state = meta.final_state.map(|f| decode_final(f, a)).transpose()?;
    if !arrays.is_empty() {
        let extra: BTreeSet<&String> = arrays.keys().collect();
        return Err(CheckpointError::Format(format!(
            "unexpected members {extra:?}"
        )));
    }
    let ck = Checkpoint {
        build: meta.build,
        identity,
        orbitals,
        final_state,
        iteration: meta.iteration,
        file_hash: Some(stored),
    };
    ck.validate()?;
    Ok(ck)
}

pub(super) fn read(path: &Path) -> Result<Checkpoint, CheckpointError> {
    let bytes = fs::read(path).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            CheckpointError::Missing {
                path: path.display().to_string(),
            }
        } else {
            io_error(path, "cannot read", &e)
        }
    })?;
    let members = read_members(bytes)?;
    let computed = checksum(members.version, &members.meta, &members.arrays);
    if computed != members.checksum {
        return Err(CheckpointError::Checksum {
            stored: members.checksum,
            computed,
        });
    }
    decode(members)
}

fn shape_error(array: &str, expected: String, found: &[usize]) -> CheckpointError {
    CheckpointError::Shape {
        array: array.to_string(),
        expected,
        found: format!("{found:?}"),
    }
}

fn check_square(name: &str, a: &Array2<f64>, nao: usize) -> Result<(), CheckpointError> {
    if a.shape() != [nao, nao] {
        return Err(shape_error(name, format!("[{nao}, {nao}]"), a.shape()));
    }
    check_finite(name, a.iter())
}

fn check_finite<'a>(
    name: &str,
    mut values: impl Iterator<Item = &'a f64>,
) -> Result<(), CheckpointError> {
    if values.all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(CheckpointError::NonFinite {
            array: name.to_string(),
        })
    }
}

/// `mos` is nao x nmo (a linearly dependent basis has nmo < nao), `eps` has nmo.
fn check_channel(
    mos_name: &str,
    mos: &Array2<f64>,
    eps_name: &str,
    eps: &[f64],
    nao: usize,
) -> Result<(), CheckpointError> {
    if mos.nrows() != nao || mos.ncols() > nao {
        return Err(shape_error(
            mos_name,
            format!("[{nao}, <={nao}]"),
            mos.shape(),
        ));
    }
    if eps.len() != mos.ncols() {
        return Err(shape_error(
            eps_name,
            format!("[{}]", mos.ncols()),
            &[eps.len()],
        ));
    }
    check_finite(mos_name, mos.iter())?;
    check_finite(eps_name, eps.iter())
}

fn check_spin_members(o: &OrbitalState) -> Result<(), CheckpointError> {
    let restricted = o.spin == Spin::Restricted;
    if restricted == o.density_beta.is_some() {
        return Err(CheckpointError::Format(format!(
            "density_beta presence does not match spin {:?}",
            o.spin
        )));
    }
    if o.mos_beta.is_some() != o.eps_beta.is_some() || (restricted && o.mos_beta.is_some()) {
        return Err(CheckpointError::Format(format!(
            "mos_beta/eps_beta presence does not match spin {:?}",
            o.spin
        )));
    }
    Ok(())
}

fn validate_orbitals(o: &OrbitalState, nao: usize) -> Result<(), CheckpointError> {
    check_spin_members(o)?;
    check_square("density_total", &o.density_total, nao)?;
    check_square("density_alpha", &o.density_alpha, nao)?;
    if let Some(d) = &o.density_beta {
        check_square("density_beta", d, nao)?;
    }
    check_channel("mos_alpha", &o.mos_alpha, "eps_alpha", &o.eps_alpha, nao)?;
    if let (Some(m), Some(e)) = (&o.mos_beta, &o.eps_beta) {
        check_channel("mos_beta", m, "eps_beta", e, nao)?;
    }
    Ok(())
}

fn validate_final(s: &FinalState, nao: usize) -> Result<(), CheckpointError> {
    for (name, value) in [
        ("energy", s.energy),
        ("one_electron_energy", s.one_electron_energy),
        ("nuclear_repulsion", s.nuclear_repulsion),
    ] {
        check_finite(name, std::iter::once(&value))?;
    }
    check_square("fock_alpha", &s.fock_alpha, nao)?;
    if let Some(f) = &s.fock_beta {
        check_square("fock_beta", f, nao)?;
    }
    if let Some((a, b)) = &s.rohf_spin_focks {
        check_square("rohf_spin_fock_alpha", a, nao)?;
        check_square("rohf_spin_fock_beta", b, nao)?;
    }
    Ok(())
}

pub(super) fn validate(ck: &Checkpoint) -> Result<(), CheckpointError> {
    let id = &ck.identity;
    let spin = format!("{:?}", ck.orbitals.spin);
    if !id
        .fields
        .iter()
        .any(|f| f.name == "spin" && f.value == spin)
    {
        return Err(CheckpointError::Format(format!(
            "the orbitals are {spin} but the identity does not say so"
        )));
    }
    check_finite("coords_bohr", id.coords_bohr.iter().flatten())?;
    check_finite("energy_conv", std::iter::once(&id.energy_conv))?;
    check_finite("density_conv", std::iter::once(&id.density_conv))?;
    validate_orbitals(&ck.orbitals, id.nao)?;
    if let Some(state) = &ck.final_state {
        validate_final(state, id.nao)?;
    }
    Ok(())
}
