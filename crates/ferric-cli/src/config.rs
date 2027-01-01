//! The TOML input file: [`Config`] with its `[molecule]`, `[basis]`, `[method]`
//! and `[output]` sections, and [`load_config`]. Each other section lives in the
//! module named for its subject.

#[cfg(test)]
mod cell_tests;
#[cfg(test)]
mod cli_wired_keys_tests;
#[cfg(test)]
mod compat_guard_tests;
mod correlation;
mod dft;
mod environment;
mod geometry;
mod guards;
mod local;
mod periodic;
mod resources;
mod response;
#[cfg(test)]
mod rpa_gradient_default_tests;
mod scf;
#[cfg(test)]
mod tddft_solver_key_tests;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
#[path = "config_doc_tests.rs"]
mod doc_tests;

#[cfg(test)]
#[path = "full_examples.rs"]
mod full_examples;

#[cfg(test)]
#[path = "shipped_examples.rs"]
mod shipped_examples;

pub use correlation::{Adc2Cfg, AttRimp2Op, CcCfg, EomCfg, Mp2Cfg};
pub use dft::{DftCfg, DispersionRequest};
pub use environment::{ExternalPotentialCfg, PcmCfg, QmmmCfg};
pub use geometry::{FrequenciesCfg, MdCfg, OptimizeCfg};
pub use local::{
    CgEnergyTargetSpec, GateCalSpec, LocalCfg, LocalDirectKnobs, LocalModel, LocalScheme, RiCfg,
};
pub use periodic::{
    periodic_plan, CellCfg, CellRelaxPlan, PeriodicJk, PeriodicPlan, PeriodicRoute,
    ANGSTROM_TO_BOHR,
};
pub use resources::{
    check_scratch_dir, parse_storage_policy, GpuSection, MemoryCfg, ParallelCfg, PrecisionCfg,
};
pub use response::{GwCfg, OpenShellReference, RpaCfg, TddftCfg};
pub use scf::{describe_jk_path, ScfCfg};
pub(crate) use scf::{is_gradient_task, re_solves_reference, scf_jk_governs};

#[cfg(test)]
use crate::{key_table, methods};
#[cfg(test)]
use environment::{default_boundary_scheme, element_from_pqr_name, parse_pqr};
#[cfg(test)]
use ferric_core::capability::X2C_KINDS;
#[cfg(test)]
use ferric_core::mol::Molecule;
#[cfg(test)]
use geometry::{parse_coord_system, parse_initial_hessian, parse_trust_update};
#[cfg(test)]
use local::FrozenCore;
use periodic::raw_keys;
#[cfg(test)]
use periodic::DEFAULT_STRESS_THRESH_GPA;
#[cfg(test)]
use resources::GpuCfg;
#[cfg(test)]
use scf::LadderRungCfg;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub molecule: MoleculeCfg,
    pub basis: BasisCfg,
    pub method: MethodCfg,
    #[serde(default)]
    pub scf: ScfCfg,
    #[serde(default)]
    pub mp2: Mp2Cfg,
    /// Optional `[cc]` section: closed-shell CCSD knobs (see [`CcCfg`]).
    /// Absent means the defaults; present on a kind that does not run
    /// closed-shell CCSD, it is refused.
    #[serde(default)]
    pub cc: Option<CcCfg>,
    /// Optional `[eom]` section: the EOM-CCSD eigensolver (see [`EomCfg`]),
    /// read by `method.kind = "eom-ccsd"` only.
    #[serde(default)]
    pub eom: Option<EomCfg>,
    /// Optional `[adc2]` section: the ADC(2) roots and solver (see
    /// [`Adc2Cfg`]), read by `method.kind = "adc2"` only.
    pub adc2: Option<Adc2Cfg>,
    #[serde(default)]
    pub optimize: OptimizeCfg,
    #[serde(default)]
    pub frequencies: FrequenciesCfg,
    /// Optional `[md]` section: Born-Oppenheimer molecular dynamics
    /// (`method.task = "md"`, see [`MdCfg`]). Required by that task, refused
    /// by every other.
    #[serde(default)]
    pub md: Option<MdCfg>,
    #[serde(default)]
    pub rpa: RpaCfg,
    #[serde(default)]
    pub gw: GwCfg,
    #[serde(default)]
    pub dft: DftCfg,
    #[serde(default)]
    pub memory: MemoryCfg,
    /// Optional `[parallel]` section: thread settings (see [`ParallelCfg`]).
    #[serde(default)]
    pub parallel: ParallelCfg,
    #[serde(default)]
    pub gpu: GpuSection,
    /// Optional `[precision]` section: which kernels may run in mixed
    /// precision, independent of the device (see [`PrecisionCfg`]).
    #[serde(default)]
    pub precision: PrecisionCfg,
    #[serde(default)]
    pub external_potential: ExternalPotentialCfg,
    /// Optional `[cosmo]` section: COSMO implicit-solvent configuration.
    /// Absent (or explicit `None`) means no solvation — byte-identical to a
    /// build with no COSMO support, per `RhfConfig.cosmo`'s convention.
    /// Reuses `ferric_scf::cosmo::CosmoConfig` directly (already
    /// `#[serde(deny_unknown_fields)]`) so there is exactly one definition
    /// of the COSMO config surface across CLI/Python/lib. `#[serde(default)]`
    /// so the section can be omitted entirely (serde does not treat a
    /// missing `Option` field as `None` automatically without it).
    #[serde(default)]
    pub cosmo: Option<ferric_scf::cosmo::CosmoConfig>,
    /// Optional `[pcm]` section: IEF-PCM implicit solvent (see [`PcmCfg`]).
    /// Absent means no solvation, byte-identical to a vacuum run
    /// (`RhfConfig.pcm = None`).
    #[serde(default)]
    pub pcm: Option<PcmCfg>,
    #[serde(default)]
    pub tddft: TddftCfg,
    /// Optional `[rt]` section: the field, time step and outputs of
    /// `method.kind = "rt-tddft"` (see [`crate::rt::RtCfg`]); refused by every
    /// other kind.
    #[serde(default)]
    pub rt: Option<crate::rt::RtCfg>,
    /// Optional `[output]` section: where the machine-readable JSON run log
    /// goes. Absent means the default (a `.ferric.jsonl` beside the input
    /// file) -- logging is ON BY DEFAULT, see [`OutputCfg`].
    #[serde(default)]
    pub output: OutputCfg,
    /// Optional `[local]` section: the local approximation of a correlated
    /// method (see [`LocalCfg`]). Absent means the method named by
    /// `method.kind` is computed exactly.
    #[serde(default)]
    pub local: Option<LocalCfg>,
    /// Optional `[f12]` section: the MP2-F12 correction of `method.kind = "rimp2"`
    /// (see [`crate::f12::F12Cfg`]). Absent means the plain RI-MP2 energy.
    #[serde(default)]
    pub f12: Option<crate::f12::F12Cfg>,
    /// Optional `[ri]` section: the RI fitting metric (see [`RiCfg`]).
    /// Absent means the Coulomb-metric fit, byte-identical to before.
    #[serde(default)]
    pub ri: Option<RiCfg>,
    /// Optional `[qmmm]` section: QM/MM embedding. Absent means no QM/MM --
    /// byte-identical to the plain single-region run, the same convention
    /// `[cosmo]` and `[external_potential]` follow.
    #[serde(default)]
    pub qmmm: Option<QmmmCfg>,
    /// Optional `[cell]` section: a 3-D periodic system (lattice, k-mesh,
    /// exchange-divergence treatment, J/K builder). Absent means the
    /// molecular CLI, unchanged. Present, `run()` hands the whole run to the
    /// `ferric-pbc` drivers (see [`PeriodicPlan`] and `crate::periodic`).
    #[serde(default)]
    pub cell: Option<CellCfg>,
    /// The validated periodic plan, resolved by [`load_config`] from `[cell]`
    /// plus the raw TOML (it needs to know which `[scf]` keys were WRITTEN,
    /// since the periodic defaults differ from the molecular ones). Not a TOML
    /// key; `None` whenever `[cell]` is absent.
    #[serde(skip)]
    pub periodic: Option<PeriodicPlan>,
    /// Optional `[cas]` section: the active space and orbital optimization of
    /// `method.kind = "casscf"` / `"nevpt2"` (see [`crate::cas::CasCfg`]);
    /// required by those kinds, refused by every other.
    #[serde(default)]
    pub cas: Option<crate::cas::CasCfg>,
    /// The validated CAS plan, resolved by [`load_config`] from `[cas]` plus
    /// the raw TOML (which `[scf]` keys were written). Not a TOML key; `None`
    /// for every kind other than `casscf` / `nevpt2`.
    #[serde(skip)]
    pub cas_plan: Option<crate::cas::CasPlan>,
    /// Optional `[opmp3]` section: the reference and model settings of
    /// `method.kind = "opmp3"` (see [`crate::opmp3::Opmp3Cfg`]); refused by
    /// every other kind.
    #[serde(default)]
    pub opmp3: Option<crate::opmp3::Opmp3Cfg>,
    /// The validated OP-MP3 plan, resolved by [`load_config`]. Not a TOML
    /// key; `None` for every kind other than `opmp3`.
    #[serde(skip)]
    pub opmp3_plan: Option<crate::opmp3::Opmp3Plan>,
    /// Optional `[cdft]` section: constrained DFT (see [`crate::cdft::CdftCfg`]).
    /// Present, `method.kind = "uhf"` runs the constrained UHF (UKS with
    /// `[dft] functional`) of Python `run_cdft`.
    #[serde(default)]
    pub cdft: Option<crate::cdft::CdftCfg>,
    /// The keys the input file writes, by section, for the refusal of keys
    /// the run does not read (`crate::key_table`). Filled by [`load_config`].
    #[serde(skip)]
    pub(crate) written_keys: BTreeMap<String, toml::Table>,
    /// One line per fitting basis generated for this run (`crate::acd_aux`).
    /// Filled by [`load_config`].
    #[serde(skip)]
    pub(crate) generated_aux: Vec<String>,
}

/// The keys of a section that serialize at all, so the ones its file set
/// (see [`Mp2Cfg::set_keys`]).
fn section_keys_set<T: Serialize>(section: &T) -> Vec<String> {
    match toml::Value::try_from(section) {
        Ok(toml::Value::Table(m)) => m.into_iter().map(|(k, _)| k).collect(),
        _ => Vec::new(),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoleculeCfg {
    pub xyz: String,
    #[serde(default)]
    pub charge: i32,
    #[serde(default = "default_multiplicity")]
    pub multiplicity: usize,
}

fn default_multiplicity() -> usize {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BasisCfg {
    pub name: Option<String>,
    pub path: Option<String>,
    /// Threshold in Hartree of every fitting basis this input spells `"acd"`
    /// or `"accd"` (default `ferric_core::basis::acd::DEFAULT_THRESHOLD`);
    /// refused when it spells none. See `crate::acd_aux`.
    pub aux_threshold: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MethodCfg {
    pub kind: String,
    #[serde(default = "default_task")]
    pub task: String,
}

fn default_task() -> String {
    "energy".into()
}

/// `[output]` section: the machine-readable JSON run log.
///
/// # Logging is ON BY DEFAULT
///
/// Omit this section entirely and the run still writes a JSON Lines log
/// (`<input-stem>.ferric.jsonl`, beside the input file). That is deliberate,
/// not an oversight: a result whose run left no artifact cannot be checked
/// afterwards, and this repo has already lost a load-bearing SCF measurement
/// that way -- a 27-atom PBE/6-31G run reported as "173 iterations, converged,
/// E = -390.3794234093" whose only log had been truncated to 275 bytes.
/// Opt-out is explicit: `json = false`.
///
/// ```toml
/// [output]
/// json = "runs/benzene.jsonl"   # custom path
/// # json = false                # opt out entirely
/// ```
///
/// The log never fails a calculation: an unopenable path warns on stderr and
/// the run continues without one (see `ferric_scf::runlog::init`).
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct OutputCfg {
    /// Where to write the JSON run log. A string is a path; `false` turns
    /// logging off; omitted uses the default path. `true` is accepted as an
    /// explicit "yes, the default path".
    #[serde(default)]
    pub json: Option<JsonLogSpec>,
}

/// The value of `[output] json`: a path, or a bool.
///
/// `#[serde(untagged)]` rather than two keys so the TOML reads the way a user
/// would write it (`json = "x.jsonl"` / `json = false`). Untagged means an
/// unusable value (a table, an integer) is reported as "did not match any
/// variant" rather than silently defaulting -- still an error, which is what
/// the config-honesty convention requires.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum JsonLogSpec {
    /// `json = false` disables the log; `json = true` requests the default path.
    Enabled(bool),
    /// `json = "path/to/run.jsonl"`.
    Path(String),
}

impl OutputCfg {
    /// Resolve `[output] json` against the input file's path to the log path
    /// to use, or `None` when the user turned logging off.
    ///
    /// Note the asymmetry with most config knobs in this file: the ABSENT case
    /// resolves to `Some(default)`, not `None`. Logging is on unless refused.
    pub fn resolve_json_path(&self, input_toml: &std::path::Path) -> Option<std::path::PathBuf> {
        match &self.json {
            None | Some(JsonLogSpec::Enabled(true)) => {
                Some(ferric_scf::runlog::default_path_for_input(input_toml))
            }
            Some(JsonLogSpec::Enabled(false)) => None,
            Some(JsonLogSpec::Path(p)) => Some(std::path::PathBuf::from(p)),
        }
    }
}

pub fn load_config(path: &str) -> Result<Config, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read config file {path:?}: {e}"))?;
    let mut cfg: Config = toml::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    // Post-parse semantic validation. `deny_unknown_fields` already rejects a
    // typo'd KEY at parse time; this catches a typo'd VALUE whose silent
    // fall-through would be worse than an error. See `MemoryCfg::validate`.
    //
    // Validating HERE rather than at the lib.rs use site means every entry
    // point is covered by construction — the CLI, and `ferric-batch`'s
    // per-child TOML rewriting, which does not go through lib.rs's checks.
    validate_loaded(&mut cfg, &text).map_err(|e| format!("{path}: {e}"))?;
    Ok(cfg)
}

/// Whether the raw TOML text writes `[scf] energy_conv` (an unparsable text
/// counts as not written; the typed parse has already accepted it).
fn scf_energy_conv_written(text: &str) -> bool {
    toml::from_str::<toml::Value>(text)
        .ok()
        .is_some_and(|raw| raw_keys(&raw, "scf").contains(&"energy_conv"))
}

/// The keys the raw TOML text writes in each of its tables, with their values.
pub(crate) fn written_keys(text: &str) -> BTreeMap<String, toml::Table> {
    let raw: toml::Table = toml::from_str(text).unwrap_or_default();
    raw.into_iter()
        .filter_map(|(section, v)| match v {
            toml::Value::Table(t) => Some((section, t)),
            _ => None,
        })
        .collect()
}

/// The post-parse checks of [`load_config`], and the `[cell]` and `[cas]`
/// plans (which need the raw TOML to see which keys were actually written).
fn validate_loaded(cfg: &mut Config, text: &str) -> Result<(), String> {
    cfg.written_keys = written_keys(text);
    crate::acd_aux::resolve(cfg)?;
    cfg.validate_loaded_values()?;
    cfg.scf.energy_conv_set = scf_energy_conv_written(text);
    if cfg.cell.is_some() {
        let raw: toml::Value = toml::from_str(text).map_err(|e| e.to_string())?;
        cfg.periodic = periodic_plan(cfg, &raw)?;
    } else {
        for (key, set) in [
            ("cell", cfg.optimize.cell.is_some()),
            ("pressure", cfg.optimize.pressure.is_some()),
            ("stress_thresh", cfg.optimize.stress_thresh.is_some()),
        ] {
            if set {
                return Err(format!(
                    "[optimize] {key} relaxes the lattice of a periodic cell and needs a [cell] \
                     section; a molecule has no lattice"
                ));
            }
        }
    }
    resolve_kind_plans(cfg, text)
}

/// The plans of the kind-specific sections that need the raw TOML text: the
/// `[cas]` and `[opmp3]` runs, and the sections and `[scf]` keys a `[cdft]` run reads.
fn resolve_kind_plans(cfg: &mut Config, text: &str) -> Result<(), String> {
    cfg.cas_plan = crate::cas::resolve_plan(cfg, text)?;
    crate::rt::check_section(cfg)?;
    cfg.opmp3_plan = crate::opmp3::resolve_plan(cfg, text)?;
    crate::cdft::check_sections(cfg, text)
}
