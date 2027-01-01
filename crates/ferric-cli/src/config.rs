use crate::key_table;
use crate::methods::{self, Functional, GradientReference};
use ferric_core::mol::Molecule;
use ferric_mp2::attenuated::DEFAULT_OMEGA_PER_ANGSTROM;
use ferric_mp2::laplace::DEFAULT_LAPLACE_POINTS;
use ferric_scf::scf_jk::defaults::{omitted_jk, OmittedJk, ReferenceClass};
// The method-kind route lists live in `ferric_core::capability`, the one
// table the CLI's checks and the Python bindings both read.
pub use ferric_core::capability::X2C_KINDS;
use ferric_core::capability::{
    COSX_GRADIENT_KINDS, ENERGY_ONLY_KINDS, OPEN_SHELL_ENERGY_KINDS, OPEN_SHELL_OPTIMIZE_KINDS,
    OPEN_SHELL_SCF_KINDS, PCM_KINDS, PCM_OPTIMIZE_KINDS,
};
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
    /// Unlike the checks in [`load_config`], this one needs the molecule, and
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

/// `[gpu]` — the optional CUDA backend. Mode `off` (default) never loads
/// CUDA; `auto` uses a device when present and prints a notice otherwise;
/// `on` makes a missing device an error. All keys also exist as
/// `FERRIC_GPU*` env vars; TOML wins.
#[derive(Deserialize, Default, Clone)]
#[serde(deny_unknown_fields)]
pub struct GpuCfg {
    /// One word that sets `mode` and `precision` together (`off`, `auto`, `on`,
    /// `mixed`, `auto-mixed`). The root key `gpu = "<preset>"` is the same.
    pub preset: Option<String>,
    pub mode: Option<String>,
    pub device: Option<usize>,
    pub memory_gb: Option<f64>,
    pub min_flops: Option<usize>,
    /// `"f64"` (default) or `"mixed"`. See the `[gpu]` table in the input reference.
    pub precision: Option<String>,
    /// Kernels allowed to run in mixed precision; requires `precision = "mixed"`.
    pub mixed_kernels: Option<Vec<String>>,
    /// Integral backend for the SCF: `"ferric"` (default, libint on the CPU)
    /// or `"cuest"` (NVIDIA cuEST on GPU 0: S, T, V and exact direct J/K; XC
    /// stays on the CPU grid). `"cuest"` needs a binary built with
    /// `--features cuest` and an sm_80+ GPU, and runs only `task = "energy"`
    /// for `rhf`/`uhf`/`ksdft` (pure or global-hybrid functionals); anything
    /// else is a hard error. See crates/ferric-cuest/README.md.
    pub backend: Option<String>,
}

/// `[gpu] backend`: `"ferric"` or `"cuest"`.
fn validate_backend(backend: Option<&str>) -> Result<(), String> {
    match backend {
        None | Some("ferric" | "cuest") => Ok(()),
        Some(b) => Err(format!(
            "[gpu] backend must be \"ferric\" or \"cuest\", got {b:?}"
        )),
    }
}

impl GpuCfg {
    /// Value checks: `mode`, `precision` and `mixed_kernels` parse and `memory_gb` is finite and > 0.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(p) = &self.preset {
            p.parse::<ferric_core::gpu::GpuPreset>()
                .map_err(|e| format!("[gpu] preset: {e}"))?;
        }
        if let Some(s) = &self.mode {
            s.parse::<ferric_core::gpu::GpuMode>()
                .map_err(|e| format!("[gpu] mode: {e}"))?;
        }
        if let Some(g) = self.memory_gb {
            if !(g.is_finite() && g > 0.0) {
                return Err(format!("[gpu] memory_gb must be finite and > 0, got {g}"));
            }
        }
        if let Some(p) = &self.precision {
            p.parse::<ferric_core::gpu::Precision>()
                .map_err(|e| format!("[gpu] precision: {e}"))?;
        }
        if let Some(ks) = &self.mixed_kernels {
            ks.join(",")
                .parse::<ferric_core::gpu::MixedKernelSet>()
                .map_err(|e| format!("[gpu] mixed_kernels: {e}"))?;
        }
        validate_backend(self.backend.as_deref())
    }

    /// The typed TOML side of the resolution. Call [`GpuCfg::validate`] first
    /// (`load_config` does); an unparsable `mode` reads as unset here.
    pub fn explicit(&self) -> ferric_core::gpu::GpuSettingsExplicit {
        ferric_core::gpu::GpuSettingsExplicit {
            cli_preset: None,
            preset: self.preset.as_deref().and_then(|s| s.parse().ok()),
            mode: self.mode.as_deref().and_then(|s| s.parse().ok()),
            device: self.device,
            memory_gb: self.memory_gb,
            min_flops: self.min_flops,
            precision: self.precision.as_deref().and_then(|s| s.parse().ok()),
            mixed_kernels: self
                .mixed_kernels
                .as_ref()
                .and_then(|ks| ks.join(",").parse().ok()),
            precision_section: Default::default(),
        }
    }
}

/// `[precision]` — mixed-precision kernels, independent of the device.
/// `mode = "f64"` (the default) runs every kernel in f64; `mode = "mixed"`
/// runs the kernels in `mixed_kernels` (default: the kernels this build
/// ships) in mixed precision. `[gpu]` chooses only device placement; its
/// `precision` / `mixed_kernels` keys are deprecated aliases of these, and a
/// key given both ways with different values is an error. A device kernel
/// needs `[gpu] mode = "auto"` or `"on"`; with `mode = "off"` only kernels with
/// a CPU mixed path are accepted (CPU-only mixed precision).
#[derive(Deserialize, Default, Clone)]
#[serde(deny_unknown_fields)]
pub struct PrecisionCfg {
    /// `"f64"` (default) or `"mixed"`. Env: `FERRIC_GPU_PRECISION`.
    pub mode: Option<String>,
    /// Kernels allowed to run in mixed precision; requires `mode = "mixed"`.
    /// Env: `FERRIC_GPU_MIXED_KERNELS` (comma-separated).
    pub mixed_kernels: Option<Vec<String>>,
}

impl PrecisionCfg {
    /// Strict value checks: `mode` parses, every `mixed_kernels` item is one
    /// known kernel name (no empty list, no comma inside an item).
    pub fn validate(&self) -> Result<(), String> {
        self.typed().map(|_| ())
    }

    /// The typed `[precision]` request, or the first malformed key.
    pub fn typed(&self) -> Result<ferric_core::gpu::PrecisionExplicit, String> {
        let mode = self
            .mode
            .as_deref()
            .map(|s| s.parse::<ferric_core::gpu::Precision>())
            .transpose()
            .map_err(|e| format!("[precision] mode: {e}"))?;
        let mixed_kernels = self
            .mixed_kernels
            .as_ref()
            .map(|ks| {
                if let Some(item) = ks.iter().find(|k| k.contains(',')) {
                    return Err(format!(
                        "[precision] mixed_kernels: kernel names are separate list items, got {item:?}"
                    ));
                }
                ks.join(",")
                    .parse::<ferric_core::gpu::MixedKernelSet>()
                    .map_err(|e| format!("[precision] mixed_kernels: {e}"))
            })
            .transpose()?;
        Ok(ferric_core::gpu::PrecisionExplicit {
            mode,
            mixed_kernels,
        })
    }
}

/// `[gpu]` as a table, or the root shorthand `gpu = "<preset>"`. TOML cannot
/// hold both under the one key `gpu`, so the parser itself refuses the pair
/// (duplicate key `gpu`).
pub enum GpuSection {
    Preset(String),
    Table(GpuCfg),
}

impl Default for GpuSection {
    fn default() -> Self {
        GpuSection::Table(GpuCfg::default())
    }
}

impl<'de> serde::Deserialize<'de> for GpuSection {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let v = toml::Value::deserialize(d)?;
        match v {
            toml::Value::String(s) => Ok(GpuSection::Preset(s)),
            toml::Value::Table(_) => GpuCfg::deserialize(v)
                .map(GpuSection::Table)
                .map_err(D::Error::custom),
            other => Err(D::Error::custom(format!(
                "gpu: expected a preset string (gpu = \"mixed\") or a [gpu] table, got {}",
                other.type_str()
            ))),
        }
    }
}

impl GpuSection {
    fn as_cfg(&self) -> GpuCfg {
        match self {
            GpuSection::Preset(p) => GpuCfg {
                preset: Some(p.clone()),
                ..Default::default()
            },
            GpuSection::Table(t) => t.clone(),
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        self.as_cfg().validate()
    }
    pub fn explicit(&self) -> ferric_core::gpu::GpuSettingsExplicit {
        self.as_cfg().explicit()
    }
    /// `[gpu] backend = "cuest"`.
    pub fn cuest_backend(&self) -> bool {
        self.as_cfg().backend.as_deref() == Some("cuest")
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct MemoryCfg {
    /// Unified memory budget (in GiB) for every method's resident 3-index
    /// tensors and MO transforms (SCF DF-JK, RI-MP2, OO-MP2, RPA, GW, CC).
    /// When set, it is threaded into ALL method configs.
    ///
    /// Every memory-budget setting shares ONE precedence chain, and **TOML/config
    /// overrides env** (highest first):
    ///   1. this field / a Python kwarg  (TOML — wins over env)
    ///   2. `FERRIC_MEM_BUDGET_GB` env (GiB)
    ///   3. legacy `FERRIC_OOC_BUDGET_GB` / `FERRIC_ERI3_BUDGET_GB` env (GiB)
    ///   4. auto: 0.8 × detected available RAM (cgroup limit ∧ MemAvailable)
    ///   5. 2 GiB fallback
    /// Leave unset to auto-detect. (The only memory-related env var with no TOML
    /// field is `FERRIC_OOC_TRACE`, a debug-print toggle — env-only by the same
    /// convention as every other `FERRIC_*_TRACE` flag, not a budget setting.)
    pub budget_gb: Option<f64>,
    /// Deprecated alias for `budget_gb`, retained so existing TOML that only set
    /// `three_index_budget_gb` still parses. Prefer `budget_gb`. When both are
    /// present, `budget_gb` wins.
    pub three_index_budget_gb: Option<f64>,
    /// Where tensors that do not fit the budget live: `"auto"` (memory when the
    /// plan fits, else disk, else recomputed; the default), `"memory"` (never use
    /// disk, refuse when memory does not fit), `"disk"` (every movable tensor on
    /// disk) or `"recompute"` (every recomputable tensor regenerated per panel,
    /// the rest on disk). All modes give bit-identical results.
    ///
    /// Precedence (highest first): this key / the Python setter, then env
    /// `FERRIC_STORAGE`, then `"auto"` — the same shape as `budget_gb`.
    pub storage: Option<String>,
    /// Directory for the scratch files of disk-backed tensors. Must exist and
    /// be a directory. Precedence: this key / the Python setter, then env
    /// `FERRIC_SCRATCH_DIR`, then `$TMPDIR` (else `/tmp`).
    pub scratch_dir: Option<String>,
}

/// Parse a `[memory] storage` value; the error names the allowed values.
pub fn parse_storage_policy(s: &str) -> Result<ferric_tensors::store::StoragePolicy, String> {
    s.parse().map_err(|e: String| format!("[memory] {e}"))
}

/// Check that a `[memory] scratch_dir` exists and is a directory.
pub fn check_scratch_dir(dir: &str) -> Result<std::path::PathBuf, String> {
    let path = std::path::PathBuf::from(dir);
    match std::fs::metadata(&path) {
        Ok(m) if m.is_dir() => Ok(path),
        Ok(_) => Err(format!("[memory] scratch_dir = {dir:?} is not a directory")),
        Err(e) => Err(format!(
            "[memory] scratch_dir = {dir:?} is not usable ({e}); create the directory first"
        )),
    }
}

impl MemoryCfg {
    /// Install `storage` / `scratch_dir` process-wide (explicit config beats
    /// env). Absent keys leave the env/default precedence untouched. Call after
    /// [`MemoryCfg::validate`], before any method runs.
    pub fn install_storage(&self) -> Result<(), String> {
        if let Some(s) = &self.storage {
            ferric_tensors::store::set_storage_policy(Some(parse_storage_policy(s)?));
        }
        if let Some(d) = &self.scratch_dir {
            ferric_tensors::store::set_scratch_dir(Some(check_scratch_dir(d)?));
        }
        Ok(())
    }

    /// The effective unified budget in GiB, preferring the new `budget_gb`
    /// field, else the deprecated `three_index_budget_gb`.
    pub fn budget_gb(&self) -> Option<f64> {
        self.budget_gb.or(self.three_index_budget_gb)
    }

    /// The unified budget in bytes for passing as an explicit `Option<usize>` to
    /// method configs / the resolver.
    ///
    /// Callers should run [`MemoryCfg::validate`] first — an unusable figure
    /// reaches `gib_to_bytes` as `0` here, which `resolve_budget` treats as
    /// "unset". [`MemoryCfg::validate`]'s doc explains why that is an inversion
    /// rather than a degradation.
    pub fn budget_bytes(&self) -> Option<usize> {
        self.budget_gb().map(ferric_core::memory::gib_to_bytes)
    }

    /// Reject a `budget_gb` that cannot mean what the user wrote.
    ///
    /// # The inversion this prevents
    ///
    /// `gib_to_bytes` maps NaN and any non-positive input to `0`, and truncates
    /// a positive-but-sub-byte figure to `0` as well. `resolve_budget` then
    /// documents `0` as "unset" (`if b > 0`) and falls through to
    /// `0.8 × detect_available_bytes()`.
    ///
    /// So `budget_gb = -4.0` (a typo'd sign), `budget_gb = 0.0` ("use no extra
    /// memory") and `budget_gb = 1e-12` each ask for the tightest possible
    /// ceiling and receive the LOOSEST one available — 80% of the whole box.
    /// That reaches every method, because `budget_bytes()` is the single value
    /// threaded into all of them, and the only trace was the audit line saying
    /// `[source: auto (0.8 × available RAM)]` where the user expected
    /// `explicit`.
    ///
    /// # Why erroring is this config's own convention
    ///
    /// Every config struct here carries `#[serde(deny_unknown_fields)]`, so a
    /// typo'd KEY is already fatal, and the string knobs
    /// (`QuadratureScheme`/`C6Source`/`DispersionPartition::parse_config_str`)
    /// all hard-error on an unknown VALUE rather than silently defaulting. The
    /// one knob that bounds memory should not be the exception — least of all
    /// when its silent-default direction is "ignore the limit entirely".
    ///
    /// # Scope
    ///
    /// The check is on the RESOLVED BYTE COUNT, not the sign of the input: a
    /// sign-only test would accept `1e-12`, which truncates to zero and inverts
    /// identically. It covers the deprecated `three_index_budget_gb` alias too,
    /// since that feeds the same [`MemoryCfg::budget_gb`] accessor.
    ///
    /// An ABSENT budget stays valid and still means auto-detect — the bug is
    /// only that an unusable PRESENT one was indistinguishable from absent.
    ///
    /// Inert on every currently-valid config: any positive figure that maps to
    /// a nonzero byte count resolves to the identical value it did before. Only
    /// inputs that today silently mean "auto" begin to error.
    pub fn validate(&self) -> Result<(), String> {
        if let Some(s) = &self.storage {
            parse_storage_policy(s)?;
        }
        if let Some(d) = &self.scratch_dir {
            check_scratch_dir(d)?;
        }
        let Some(gb) = self.budget_gb() else {
            return Ok(()); // absent: auto-detect, as documented.
        };
        let which = if self.budget_gb.is_some() {
            "budget_gb"
        } else {
            "three_index_budget_gb (budget_gb)"
        };
        if !gb.is_finite() || gb <= 0.0 {
            return Err(format!(
                "[memory] {which} = {gb} is not a usable budget: it must be finite and > 0. \
                 A non-positive or NaN value resolves to 0 bytes, which ferric treats as \
                 \"unset\" and replaces with 0.8 x available RAM — the opposite of what you \
                 asked for. Remove the key to request auto-detection explicitly."
            ));
        }
        if ferric_core::memory::gib_to_bytes(gb) == 0 {
            return Err(format!(
                "[memory] {which} = {gb} rounds to 0 bytes, which ferric treats as \"unset\" \
                 and replaces with 0.8 x available RAM — the opposite of what you asked for. \
                 Use a value of at least 1e-9 GiB, or remove the key to request auto-detection."
            ));
        }
        Ok(())
    }
}

/// `[parallel]` — thread settings.
///
/// The rayon thread count (parallel regions: integrals, J/K, XC, quadrature)
/// is `RAYON_NUM_THREADS` (default: every logical CPU). Parallel regions run
/// OpenBLAS at 1 thread unless `OPENBLAS_NUM_THREADS` says otherwise — rayon x
/// BLAS threads above the core count oversubscribes, which is the user's call.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct ParallelCfg {
    /// OpenBLAS threads for serial sections: the per-iteration Fock
    /// diagonalization, orthogonalizer and density GEMMs, and the other dense
    /// linear algebra that runs outside parallel regions. Explicit settings
    /// bypass the physical-core cap but remain clamped to OpenBLAS MAX_THREADS;
    /// on Windows explicit settings are limited to one thread.
    /// Absent: `FERRIC_BLAS_THREADS` if set, else the rayon thread count capped
    /// to the physical core count. `1` makes results bit-identical across
    /// thread counts; any other value lets OpenBLAS split reductions by thread
    /// count, which moves results at the last bit (about 1e-14 relative).
    pub blas_threads: Option<usize>,
}

impl ParallelCfg {
    /// `blas_threads = 0` is refused: omit the key for the default.
    pub fn validate(&self) -> Result<(), String> {
        if self.blas_threads == Some(0) {
            return Err(
                "[parallel] blas_threads = 0: use a positive thread count, or remove \
                        the key for the default (the rayon thread count)"
                    .to_string(),
            );
        }
        Ok(())
    }
}

#[derive(Deserialize, Default, Clone)]
#[serde(deny_unknown_fields)]
pub struct DftCfg {
    /// XC functional name: "LDA", "PBE", "B3LYP", "HSE06-V", or any libxc name.
    pub functional: Option<String>,
    /// Double-hybrid adiabatic-connection parameter λ scaling the WFT
    /// correlation (ωB97X-L-V, paper eqn 27). `None` → the published value
    /// carried by `DoubleHybridConfig::default()` (0.6). Only read by
    /// `method.kind = "wb97x-l-v"`.
    pub lambda: Option<f64>,
    /// Double-hybrid range-separation parameter ω in Bohr⁻¹. `None` → the
    /// published value carried by `DoubleHybridConfig::default()` (0.1).
    /// Only read by `method.kind = "wb97x-l-v"`.
    pub omega: Option<f64>,
    /// Angular-grid pruning scheme for the main DFT grid.
    ///
    ///   omitted            — `nwchem-radial` (the production grid; see
    ///                        `AtomicGridConfig::production`).
    ///   `"none"`           — flat grid, every radial shell at the full
    ///                        Lebedev order (with `grid_weight_cut = 0`, the
    ///                        pre-production default exactly).
    ///   `"nwchem"`         — NWChem-style 5-region angular pruning. Removes
    ///                        ~23% of grid points at 75x110 for a live-SCF
    ///                        energy shift well inside the PySCF reference
    ///                        tolerances (see
    ///                        `ferric-dft/tests/grid_prune_live_scf.rs`).
    ///   `"nwchem-radial"`  — `nwchem` plus fewer radial shells on H/He/Li-Ne.
    ///   `"defgrid1"`..`"defgrid3"` — ORCA DEFGRIDs (fix their own sizes).
    ///
    /// Unknown values are a hard error (`PruneScheme::parse_config_str`).
    ///
    /// Applies to the main grid ONLY — the VV10/NLC grid stays unpruned,
    /// because pruning has no valid table at its 50x50 angular order.
    ///
    /// Optimize / frequency runs differentiate the pruned energy they
    /// converged (the XC grid-response term is built on the pruned grid).
    pub grid_prune: Option<String>,
    /// Radial points per atom on the MAIN DFT grid. Omitted = the library
    /// default (`AtomicGridConfig::for_functional`: 75, or 150 for a meta-GGA).
    /// Must be > 0. Same meaning
    /// as the Python `grid_radial=` kwarg.
    ///
    /// Optimize / frequency runs use the same grid for the analytic XC
    /// gradient as for the energy.
    pub grid_radial: Option<usize>,
    /// Lebedev order (angular points per radial shell) on the MAIN DFT grid.
    /// Omitted = the library default (302, or 434 for a meta-GGA). Must be a supported Lebedev order
    /// (`ferric_dft::prune::SUPPORTED_LEBEDEV_ORDERS`); anything else is an
    /// error here rather than a panic inside the grid build.
    pub grid_angular: Option<usize>,
    /// Grid weight cutoff on the MAIN DFT grid (ORCA's `WeightCut`): drop every
    /// grid point whose final weight (radial x angular x Becke partition) has
    /// `|w| < grid_weight_cut`. Omitted = the production cutoff,
    /// `ferric_dft::grid::DEFAULT_WEIGHT_CUT` (1e-14); `0` turns it off. Must
    /// be finite and `>= 0` (anything else is an error). Same meaning as the
    /// Python `grid_weight_cut=` kwarg.
    ///
    /// Optimize / frequency runs differentiate the cut energy they converged
    /// (the XC grid-response term drops the same points). Applies to the main
    /// grid only; the VV10/NLC grid is uncut.
    pub grid_weight_cut: Option<f64>,
    /// Atomic partition of the MAIN DFT grid: `"ssf"` (Stratmann-Scuseria-Frisch,
    /// the default) or `"becke"` (Becke 1988, the default before Dec 2026;
    /// `"stratmann"` is accepted for `"ssf"`). Omitted = the production
    /// partition, `ferric_dft::grid::DEFAULT_PARTITION`. Unknown values are a
    /// hard error. Both use Becke's atomic-size adjustment; they differ in the
    /// cell smoothing, by about the grid's own quadrature error (see
    /// `AtomicGridConfig::partition`). Optimize / frequency runs differentiate
    /// the partition they converged. Same as the Python `grid_partition=` kwarg.
    pub grid_partition: Option<String>,
    /// Empirical dispersion correction to ADD to the SCF energy.
    ///
    ///   omitted / absent  — no correction. The reported energy is the plain
    ///                       KS-DFT energy, exactly as before this key existed.
    ///   `"d3bj"`          — Grimme D3(BJ), using the damping parameters
    ///                       published for `functional`.
    ///   `"d3bj(<name>)"`  — D3(BJ) using `<name>`'s published parameters
    ///                       instead, for when ferric's XC name and the D3
    ///                       fit's name differ (e.g. a libxc spelling).
    ///   `"mbd"`           — MBD@rsSCS on Hirshfeld volumes of the SCF
    ///                       density, with the β published for `functional`
    ///                       (PBE 0.83, PBE0 0.85, HSE06 0.85).
    ///   `"mbd(<name>)"`   — MBD@rsSCS with `<name>`'s published β.
    ///
    /// Unknown values are a hard error, and so is a functional with no
    /// published D3(BJ) fit or MBD β: the correction is FITTED per functional, so
    /// substituting another one's parameters would silently change the answer.
    /// There is deliberately no "off" value that reports a 0.0 correction --
    /// absent means absent.
    pub dispersion: Option<String>,
}

impl DftCfg {
    /// True when any main-grid SIZE key is set (`grid_radial`/`grid_angular`).
    pub fn sets_grid_size(&self) -> bool {
        self.grid_radial.is_some() || self.grid_angular.is_some()
    }

    /// Whether any main-grid key (`grid_radial`, `grid_angular`,
    /// `grid_prune`, `grid_weight_cut`, `grid_partition`) is set.
    pub fn sets_any_grid_key(&self) -> bool {
        self.sets_grid_size()
            || self.grid_prune.is_some()
            || self.grid_weight_cut.is_some()
            || self.grid_partition.is_some()
    }

    /// `[dft] grid_partition`, strictly parsed: `Ok(None)` when unset (the
    /// caller then keeps the production partition), the scheme when set, and an
    /// error for any other value.
    pub fn grid_partition(&self) -> Result<Option<ferric_dft::becke::PartitionScheme>, String> {
        self.grid_partition
            .as_deref()
            .map(|p| {
                ferric_dft::becke::PartitionScheme::parse_config_str(p)
                    .map_err(|e| format!("[dft] grid_partition: {e}"))
            })
            .transpose()
    }

    /// `[dft] grid_weight_cut`, strictly checked: `Ok(None)` when unset (the
    /// caller then keeps the production cutoff) or `0` (off), `Ok(Some(cut))`
    /// for a finite `cut > 0`, and an error for a negative, NaN or infinite
    /// value (never silently "off").
    pub fn grid_weight_cut(&self) -> Result<Option<f64>, String> {
        match self.grid_weight_cut {
            None => Ok(None),
            Some(c) if c.is_finite() && c >= 0.0 => Ok((c > 0.0).then_some(c)),
            Some(c) => Err(format!(
                "[dft] grid_weight_cut = {c} is invalid: it must be a finite number >= 0 \
                 (e.g. 1e-14; omitted = the 1e-14 default, 0 = no cutoff)"
            )),
        }
    }

    /// The main KS grid for `RhfConfig::dft_grid`, from `grid_radial` /
    /// `grid_angular` and an already-parsed `grid_prune` scheme.
    ///
    /// `[dft] grid_weight_cut` (see [`Self::grid_weight_cut`]) sets the
    /// config's `weight_cut`.
    ///
    /// All unset returns `None`: the default grid of the run's functional `xc`
    /// (`AtomicGridConfig::for_functional`: 150x434 for a meta-GGA, else
    /// 75x302; nwchem-radial, 1e-14 weight cutoff), which every KS path
    /// resolves `None` to. Any one set
    /// materialises an explicit config: unset sizes from that grid, and an
    /// unset `grid_prune` / `grid_weight_cut` keeps its scheme / cutoff
    /// (`AtomicGridConfig::production_sized`; `"none"` / `0` turn them off).
    /// Mirrors the Python `resolve_dft_grid` (same checks, same defaults), so
    /// `[dft] grid_radial = 99` and `grid_radial=99` build the same grid.
    pub fn grid_config(
        &self,
        prune: Option<ferric_dft::prune::PruneScheme>,
        xc: Option<&str>,
    ) -> Result<Option<ferric_dft::grid::AtomicGridConfig>, String> {
        let weight_cut = self.grid_weight_cut()?;
        self.refuse_sizes_with_defgrid(prune)?;
        if !self.sets_any_grid_key() {
            return Ok(None);
        }
        self.explicit_grid(prune, weight_cut, xc).map(Some)
    }

    /// The explicit grid [`Self::grid_config`] builds once any grid key is
    /// set: unset sizes from the default grid of `xc`, and an unset `grid_prune` /
    /// `grid_weight_cut` keeps the production scheme / cutoff at that size.
    fn explicit_grid(
        &self,
        prune: Option<ferric_dft::prune::PruneScheme>,
        weight_cut: Option<f64>,
        xc: Option<&str>,
    ) -> Result<ferric_dft::grid::AtomicGridConfig, String> {
        let default = ferric_dft::grid::AtomicGridConfig::for_functional(xc);
        let n_radial = self.grid_radial.unwrap_or(default.n_radial);
        let n_angular = self.grid_angular.unwrap_or(default.n_angular);
        let sized = ferric_dft::grid::AtomicGridConfig::production_sized(n_radial, n_angular);
        let prune = self.grid_prune.as_ref().map_or(sized.prune, |_| prune);
        let weight_cut = self
            .grid_weight_cut
            .map_or(sized.weight_cut, |_| weight_cut);
        let partition = self.grid_partition()?.unwrap_or(sized.partition);
        validate_grid_sizes(n_radial, n_angular, prune)?;
        Ok(ferric_dft::grid::AtomicGridConfig {
            n_radial,
            n_angular,
            prune,
            weight_cut,
            partition,
        })
    }

    /// `grid_prune = "defgrid1/2/3"` fixes both grid sizes, so an explicit
    /// `grid_radial` / `grid_angular` beside it is an error, not ignored.
    fn refuse_sizes_with_defgrid(
        &self,
        prune: Option<ferric_dft::prune::PruneScheme>,
    ) -> Result<(), String> {
        let defgrid = matches!(prune, Some(ferric_dft::prune::PruneScheme::DefGrid(_)));
        if defgrid && (self.grid_radial.is_some() || self.grid_angular.is_some()) {
            return Err(
                "[dft] grid_prune = \"defgrid1/2/3\" fixes the radial and angular \
                        grid; remove grid_radial / grid_angular"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// The checks every explicit `[dft]` grid passes: a positive radial count, a
/// supported Lebedev order, and a prune scheme that has a table for it.
fn validate_grid_sizes(
    n_radial: usize,
    n_angular: usize,
    prune: Option<ferric_dft::prune::PruneScheme>,
) -> Result<(), String> {
    use ferric_dft::prune::{validate_xc_scheme, SUPPORTED_LEBEDEV_ORDERS};
    if n_radial == 0 {
        return Err("[dft] grid_radial must be > 0".to_string());
    }
    if !SUPPORTED_LEBEDEV_ORDERS.contains(&n_angular) {
        return Err(format!(
            "[dft] grid_angular = {n_angular} is not a supported Lebedev order \
             (supported: {SUPPORTED_LEBEDEV_ORDERS:?})"
        ));
    }
    if let Some(scheme) = prune {
        validate_xc_scheme(scheme, n_angular).map_err(|e| format!("[dft] grid_prune: {e}"))?;
    }
    Ok(())
}

/// What `[dft] dispersion` asked for, after strict parsing.
#[derive(Debug, Clone, PartialEq)]
pub enum DispersionRequest {
    /// D3(BJ) with the named functional's published damping parameters.
    D3Bj { functional: String },
    /// MBD@rsSCS (Ambrosetti et al., JCP 140, 18A508 (2014)) with the named
    /// functional's published range-separation β. Parsing guarantees β exists
    /// for `functional` (see [`ferric_rpa::dispersion::mbd_rsscs_beta_for_functional`]).
    Mbd { functional: String },
}

/// Every accepted `[dft] dispersion` spelling, for error messages.
const DISPERSION_SPELLINGS: &str =
    "\"d3bj\", \"d3(bj)\", \"d3bj(<functional>)\", \"mbd\" or \"mbd(<functional>)\"";

impl DispersionRequest {
    /// Parse the `[dft] dispersion` value.
    ///
    /// `xc` is the functional being run, used when the value does not name one
    /// explicitly. Strict by this config's convention: an unknown value is an
    /// error, never a silent no-op. For MBD the functional must have a
    /// published β; an unlisted one is an error here, never a default β.
    pub fn parse_config_str(s: &str, xc: Option<&str>) -> Result<Self, ferric_core::FerricError> {
        let v = s.trim();
        let lower = v.to_ascii_lowercase();
        let d3 = |f: &str| -> Result<Self, ferric_core::FerricError> {
            Ok(DispersionRequest::D3Bj {
                functional: f.to_string(),
            })
        };
        let mbd = |f: &str| -> Result<Self, ferric_core::FerricError> {
            ferric_rpa::dispersion::mbd_rsscs_beta_for_functional(f).map_err(|e| {
                ferric_core::FerricError::General(format!("[dft] dispersion = {v:?}: {e}"))
            })?;
            Ok(DispersionRequest::Mbd {
                functional: f.to_string(),
            })
        };
        let running = |spelling: &str, example: &str| {
            xc.ok_or_else(|| {
                ferric_core::FerricError::General(format!(
                    "[dft] dispersion = \"{spelling}\" needs [dft] functional to know which \
                     parameters to use, or name one explicitly as \"{example}\"."
                ))
            })
        };
        if lower == "d3bj" || lower == "d3(bj)" {
            return d3(running("d3bj", "d3bj(pbe)")?);
        }
        if lower == "mbd" {
            return mbd(running("mbd", "mbd(pbe)")?);
        }
        let named = |prefix: &str| -> Result<Option<String>, ferric_core::FerricError> {
            match lower.strip_prefix(prefix).and_then(|r| r.strip_suffix(')')) {
                None => Ok(None),
                Some(rest) if rest.trim().is_empty() => Err(ferric_core::FerricError::General(
                    format!("[dft] dispersion = \"{prefix})\" names no functional"),
                )),
                Some(rest) => Ok(Some(rest.trim().to_string())),
            }
        };
        if let Some(f) = named("d3bj(")? {
            return d3(&f);
        }
        if let Some(f) = named("mbd(")? {
            return mbd(&f);
        }
        Err(ferric_core::FerricError::General(format!(
            "unknown [dft] dispersion value {v:?}; expected {DISPERSION_SPELLINGS}. \
             Omit the key entirely for no dispersion correction -- there is no value \
             that means \"compute zero\"."
        )))
    }
}

/// One `[[external_potential.point_charges]]` entry: a fixed classical charge
/// (units: e for `q`, Bohr for coordinates) contributing to the one-electron
/// Hamiltonian and nuclear-repulsion-like energy term.
///
/// With `width` set, the charge is Gaussian-SMEARED instead of a point:
/// density `q (ζ/π)^{3/2} exp(-ζ r²)` with `ζ = 1/width²`, potential
/// `q·erf(r/width)/r` (PySCF `mm_charge(radii=)` convention; the same
/// `(q, x, y, z, width)` Bohr/Bohr tuples as the Python `smeared_charges=`
/// kwarg, `ferric_core::external_potential::SmearedCharge`). `width` is in
/// **Bohr** and must be finite and `> 0`: `width → 0` is the point-charge
/// limit, which is spelled by omitting the key, so `width = 0` is an error
/// rather than a second way to write a point charge.
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct PointChargeCfg {
    pub q: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    /// Gaussian width in Bohr (`ζ = 1/width²`). Absent = point charge.
    pub width: Option<f64>,
}

/// The `[external_potential]` TOML section: an array of fixed point (or
/// Gaussian-smeared, see [`PointChargeCfg::width`]) charges plus an optional
/// uniform external electric field (a.u.).
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct ExternalPotentialCfg {
    #[serde(default)]
    pub point_charges: Vec<PointChargeCfg>,
    pub field: Option<[f64; 3]>,
}

impl ExternalPotentialCfg {
    /// Refuse a smeared-charge `width` that is not finite and `> 0`, naming
    /// the offending entry (zero-based) so a long charge list can be fixed.
    pub fn validate(&self) -> Result<(), String> {
        for (i, pc) in self.point_charges.iter().enumerate() {
            if let Some(w) = pc.width {
                if !w.is_finite() || w <= 0.0 {
                    return Err(format!(
                        "[external_potential] point_charges[{i}]: width = {w} must be finite \
                         and > 0 (Bohr). Omit `width` for a point charge."
                    ));
                }
            }
        }
        Ok(())
    }

    /// Convert into the solver-facing type. Returns `None` when both
    /// `point_charges` is empty and `field` is unset (a true no-op,
    /// matching `RhfConfig.external_potential`'s `None` default). Entries
    /// with a `width` go to `smeared_charges`, the rest to `point_charges`,
    /// each in file order. Widths are validated by [`Self::validate`], which
    /// [`load_config`] runs.
    pub fn to_external_potential(
        &self,
    ) -> Option<ferric_core::external_potential::ExternalPotential> {
        if self.point_charges.is_empty() && self.field.is_none() {
            return None;
        }
        Some(ferric_core::external_potential::ExternalPotential {
            point_charges: self
                .point_charges
                .iter()
                .filter_map(PointChargeCfg::as_point)
                .collect(),
            smeared_charges: self
                .point_charges
                .iter()
                .filter_map(PointChargeCfg::as_smeared)
                .collect(),
            field: self.field,
        })
    }
}

impl PointChargeCfg {
    /// This entry as a point charge, or `None` when it carries a `width`.
    fn as_point(&self) -> Option<ferric_core::external_potential::PointCharge> {
        let (q, x, y, z) = (self.q, self.x, self.y, self.z);
        match self.width {
            None => Some(ferric_core::external_potential::PointCharge { q, x, y, z }),
            Some(_) => None,
        }
    }

    /// This entry as a Gaussian-smeared charge, or `None` without a `width`.
    fn as_smeared(&self) -> Option<ferric_core::external_potential::SmearedCharge> {
        let (q, x, y, z) = (self.q, self.x, self.y, self.z);
        self.width
            .map(|width| ferric_core::external_potential::SmearedCharge { q, x, y, z, width })
    }
}

/// The `[pcm]` TOML section: IEF-PCM implicit solvent (`ferric_pcm`),
/// threaded into `RhfConfig.pcm`.
///
/// Exactly one of `epsilon` (a dielectric constant, finite and > 1) or
/// `solvent` (a name from `ferric_pcm::NAMED_SOLVENTS`, the same table the
/// Python `solvent=` kwarg reads) is required; `lebedev_order` (one of
/// `ferric_pcm::SUPPORTED_LEBEDEV_ORDERS`; default 110) sets the tesserae per atomic sphere. The
/// remaining `PcmConfig` knobs (Bondi scale 1.2, Gaussian-smeared S/D) stay
/// at the library defaults, as they do in Python.
///
/// Which kinds/tasks honour it is decided by
/// [`Config::validate_cli_wired_keys`]: the reaction field enters the SCF, so
/// kinds whose reported number is the SCF (or, for `pdep-rpa`, an SCF-plus-
/// correlation total on that reference) accept it; `task = "optimize"` is
/// accepted for the SCF kinds, whose gradients carry the analytic IEF-PCM
/// term; every other task refuses it.
#[derive(Deserialize, Default, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct PcmCfg {
    /// Solvent dielectric constant (finite, > 1). Mutually exclusive with
    /// `solvent`.
    pub epsilon: Option<f64>,
    /// Named solvent (case-insensitive), e.g. `"water"` (ε = 78.4). Mutually
    /// exclusive with `epsilon`. An unknown name is an error, never vacuum.
    pub solvent: Option<String>,
    /// Lebedev order per atomic sphere. Default 110.
    pub lebedev_order: Option<usize>,
    /// Optical dielectric constant (`n²`) of the nonequilibrium TDDFT
    /// response. Read by `tda` / `tddft` only; default `n²` of a named
    /// `solvent`, required with a numeric `epsilon`.
    pub eps_optical: Option<f64>,
}

/// A `FerricError`'s message without the variant's "General error: " prefix.
fn ferric_msg(e: ferric_core::FerricError) -> String {
    match e {
        ferric_core::FerricError::General(m) => m,
        other => other.to_string(),
    }
}

impl PcmCfg {
    /// Build the library config, strictly: both or neither of
    /// `epsilon`/`solvent`, a non-physical dielectric, an unknown solvent or
    /// an unsupported Lebedev order is an error.
    pub fn to_pcm_config(&self) -> Result<ferric_pcm::PcmConfig, String> {
        use ferric_pcm::PcmConfig;
        let base = match (self.epsilon, self.solvent.as_deref()) {
            (Some(_), Some(_)) => {
                return Err("[pcm] sets both epsilon and solvent; give exactly one \
                            (a solvent name IS a dielectric constant)"
                    .to_string())
            }
            (None, None) => {
                return Err("[pcm] needs epsilon (a dielectric constant) or solvent \
                            (a name such as \"water\"); remove the section for vacuum"
                    .to_string())
            }
            (Some(eps), None) => PcmConfig::with_epsilon(eps)
                .map_err(|e| format!("[pcm] epsilon: {}", ferric_msg(e)))?,
            (None, Some(name)) => PcmConfig::for_solvent(name)
                .map_err(|e| format!("[pcm] solvent: {}", ferric_msg(e)))?,
        };
        match self.lebedev_order {
            Some(order) => base
                .with_lebedev_order(order)
                .map_err(|e| format!("[pcm] lebedev_order: {}", ferric_msg(e))),
            None => Ok(base),
        }
    }
}

#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct OptimizeCfg {
    pub max_steps: Option<usize>,
    pub g_max_thresh: Option<f64>,
    pub g_rms_thresh: Option<f64>,
    pub e_conv: Option<f64>,
    pub trust_radius: Option<f64>,
    /// Coordinate system for the BFGS search: `"cartesian"` (the default) or
    /// `"internal"` / `"redundant-internal"`.
    ///
    /// Parsed by [`parse_coord_system`], which is STRICT: an unrecognized value
    /// is an error, never a silent fall back to the default. A user who typo'd
    /// `"internals"` asked for internals and must be told they did not get
    /// them.
    pub coordinates: Option<String>,
    /// Initial Hessian: `"simple"` (identity in Cartesians, Schlegel diagonal
    /// in internals) or `"lindh"` (Lindh 1995 model Hessian). Unset takes
    /// `ferric_scf::optimize::DEFAULT_INITIAL_HESSIAN`. Strict parser.
    pub initial_hessian: Option<String>,
    /// Trust-radius rule: `"fixed"` or `"ratio"` (actual/predicted energy
    /// ratio, uphill steps rejected). Unset takes the library default. Strict.
    pub trust_update: Option<String>,
    /// Start each geometry's SCF from the previous geometry's converged MOs
    /// (`ferric_scf::warm_start`) instead of the default guess. Default
    /// `true`; `false` re-guesses every geometry from scratch (the behaviour
    /// before warm start existed). Covers the SCF optimizers and the RI-MP2 /
    /// PDEP-RPA optimizers (the RHF under each step; for PDEP-RPA also the
    /// displaced RHFs of its finite-difference gradient, each started from
    /// that step's reference RHF). With `[cell]`, the k-point RHF / RKS
    /// optimizers warm-start from the previous step's `D(k)`; `true` on any
    /// other periodic route is an error ([`periodic_warm_start`]).
    pub scf_warm_start: Option<bool>,
    /// Periodic (`[cell]`) optimization only: `"fixed"` (the default: atoms move
    /// at a fixed lattice), `"full"` (lattice shape and volume relax with the
    /// atoms, driven by the analytic stress) or `"isotropic"` (volume only,
    /// shape fixed). Strict: [`resolve_cell_relax`].
    pub cell: Option<String>,
    /// External pressure `P` in GPa of a variable-cell optimization (default
    /// 0): the optimizer minimizes the enthalpy `E + P Omega`. Needs
    /// `cell = "full" | "isotropic"`.
    pub pressure: Option<f64>,
    /// Stress convergence threshold in GPa of a variable-cell optimization:
    /// `max |sigma + P I|` must fall below it, besides the energy and gradient
    /// thresholds (default [`DEFAULT_STRESS_THRESH_GPA`]). Needs
    /// `cell = "full" | "isotropic"`.
    pub stress_thresh: Option<f64>,
    /// Keep the optimizer state (geometry, gradient, inverse-Hessian
    /// estimate, trust radius, step count) in a resume file after every step
    /// and continue from it: `true` for `<input stem>.opt-resume.json` beside
    /// the input, or a path. Default off. A file written for another
    /// calculation or build is an error. See `crate::geom_resume`.
    pub resume: Option<crate::geom_resume::ResumeKey>,
}

/// `[md]` -- Born-Oppenheimer molecular dynamics (`method.task = "md"`) on
/// the RHF/RKS, UHF/UKS or ROHF/ROKS surface (`ferric_scf::run_aimd`, the
/// `ferric-md` integrators). User units: fs, K, ps^-1.
#[derive(Deserialize, Default, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct MdCfg {
    /// Number of time steps (required).
    pub n_steps: Option<usize>,
    /// Time step in fs (default 0.5).
    pub dt_fs: Option<f64>,
    /// `"nve"` (default, velocity Verlet), `"berendsen"` (needs `tau_fs`) or
    /// `"langevin"` (BAOAB, needs `friction_per_ps`). Strict.
    pub thermostat: Option<String>,
    /// Target temperature in K; required by berendsen and langevin.
    pub temperature_k: Option<f64>,
    /// Maxwell-Boltzmann initial-velocity temperature in K (unset:
    /// `temperature_k`; neither: zero initial velocities).
    pub init_temperature_k: Option<f64>,
    /// Berendsen coupling time in fs (berendsen only).
    pub tau_fs: Option<f64>,
    /// Langevin friction in 1/ps (langevin only).
    pub friction_per_ps: Option<f64>,
    /// Seed of the initial velocities and the Langevin noise (default 0).
    pub seed: Option<u64>,
    /// Remove the centre-of-mass motion (default true).
    pub remove_com_motion: Option<bool>,
    /// Record every `stride`-th step (default 1).
    pub stride: Option<usize>,
    /// Start each step's SCF from the previous step's orbitals (default true).
    pub scf_warm_start: Option<bool>,
    /// Multi-frame XYZ trajectory (Angstrom); default `<input stem>.md.xyz`
    /// beside the input file.
    pub trajectory: Option<String>,
    /// Energy CSV; default `<input stem>.md.csv` beside the input file.
    pub energies: Option<String>,
}

impl MdCfg {
    /// The `ferric_md::MdConfig` these keys describe, validated (thermostat
    /// parameters, temperatures, time step, stride).
    ///
    /// # Errors
    ///
    /// A message prefixed `[md]` naming the bad key.
    pub fn md_config(&self) -> Result<ferric_md::MdConfig, String> {
        let n_steps = self.n_steps.ok_or(
            "[md] n_steps is required with method.task = \"md\" (the number of time steps)",
        )?;
        let thermostat = ferric_md::Thermostat::parse_config_str(
            self.thermostat.as_deref().unwrap_or("nve"),
            self.tau_fs,
            self.friction_per_ps,
        )
        .map_err(|e| format!("[md] {e}"))?;
        let d = ferric_md::MdConfig::default();
        let config = ferric_md::MdConfig {
            n_steps,
            dt_fs: self.dt_fs.unwrap_or(d.dt_fs),
            thermostat,
            temperature_k: self.temperature_k,
            init_temperature_k: self.init_temperature_k,
            initial_velocities: None,
            seed: self.seed.unwrap_or(d.seed),
            remove_com_motion: self.remove_com_motion.unwrap_or(d.remove_com_motion),
            stride: self.stride.unwrap_or(d.stride),
            keep_trajectory: false,
        };
        config
            .validate(1)
            .map_err(|e| format!("[md] {}", ferric_msg(e)))?;
        Ok(config)
    }

    /// The trajectory and energy file paths: the keys as written, else
    /// `<input stem>.md.xyz` / `.md.csv` beside `toml_path`.
    #[must_use]
    pub fn output_paths(
        &self,
        toml_path: &std::path::Path,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let beside = |ext: &str| toml_path.with_extension(ext);
        (
            self.trajectory
                .as_ref()
                .map_or_else(|| beside("md.xyz"), std::path::PathBuf::from),
            self.energies
                .as_ref()
                .map_or_else(|| beside("md.csv"), std::path::PathBuf::from),
        )
    }
}

impl Config {
    /// The `[md]` / `task = "md"` rules, checked at load time: the section
    /// and the task go together, `n_steps` is set, the kind has an analytic
    /// SCF gradient (`crate::methods`), the keys are consistent
    /// ([`MdCfg::md_config`]), and no feature the AIMD driver does not
    /// differentiate is present.
    pub fn validate_md(&self) -> Result<(), String> {
        let task = self.method.task.as_str();
        let kind = self.method.kind.as_str();
        let Some(md) = self.md.as_ref().filter(|_| task == "md") else {
            return match (task, &self.md) {
                ("md", None) => Err(
                    "method.task = \"md\" needs an [md] section with n_steps (the number of \
                     time steps)"
                        .to_string(),
                ),
                (_, Some(_)) => Err(format!(
                    "[md] is read by method.task = \"md\" only; task = \"{task}\" would \
                     silently ignore it"
                )),
                _ => Ok(()),
            };
        };
        if !methods::entry(kind).md {
            return Err(format!(
                "method.task = \"md\" is supported for method.kind = {} only (got \"{kind}\"): \
                 molecular dynamics follows the analytic SCF gradient",
                methods::quoted(|m| m.md)
            ));
        }
        let refused = [
            ("[cell]", self.cell.is_some()),
            ("[qmmm]", self.qmmm.is_some()),
            ("[cosmo]", self.cosmo.is_some()),
            ("[pcm]", self.pcm.is_some()),
            ("[scf] relativistic", self.scf.relativistic.is_some()),
            ("[scf] symmetry", self.scf.symmetry),
        ];
        if let Some((what, _)) = refused.iter().find(|(_, set)| *set) {
            return Err(format!(
                "{what} is not supported with method.task = \"md\": the molecular dynamics \
                 driver follows the gas-phase molecular SCF gradient only (no periodic, QM/MM, \
                 solvated, relativistic or symmetry-blocked dynamics). Remove {what}."
            ));
        }
        md.md_config().map(|_| ())
    }
}

/// Parse the `[optimize] initial_hessian` key (strict).
///
/// # Errors
///
/// Returns a message naming the accepted values if `s` is not one of them.
pub fn parse_initial_hessian(s: &str) -> Result<ferric_scf::optimize::InitialHessian, String> {
    ferric_scf::optimize::InitialHessian::parse_config_str(s)
        .map_err(|e| e.replacen("initial_hessian", "[optimize] initial_hessian", 1))
}

/// Parse the `[optimize] trust_update` key (strict).
///
/// # Errors
///
/// Returns a message naming the accepted values if `s` is not one of them.
pub fn parse_trust_update(s: &str) -> Result<ferric_scf::optimize::TrustUpdate, String> {
    ferric_scf::optimize::TrustUpdate::parse_config_str(s)
        .map_err(|e| e.replacen("trust_update", "[optimize] trust_update", 1))
}

impl OptimizeCfg {
    /// The `[optimize]` keys of a molecular geometry search, unset ones at
    /// [`OptimizeConfig::default`](ferric_scf::optimize::OptimizeConfig); no
    /// restart file.
    pub fn search_config(
        &self,
    ) -> Result<ferric_scf::optimize::OptimizeConfig, crate::error::CliError> {
        let d = ferric_scf::optimize::OptimizeConfig::default();
        let (initial_hessian, trust_update) = self.search_options()?;
        let coord_system = self
            .coordinates
            .as_deref()
            .map(parse_coord_system)
            .transpose()
            .map_err(|e| crate::error::CliError::verbatim(format!("error in [optimize]: {e}")))?;
        Ok(ferric_scf::optimize::OptimizeConfig {
            max_steps: self.max_steps.unwrap_or(d.max_steps),
            g_max_thresh: self.g_max_thresh.unwrap_or(d.g_max_thresh),
            g_rms_thresh: self.g_rms_thresh.unwrap_or(d.g_rms_thresh),
            e_conv: self.e_conv.unwrap_or(d.e_conv),
            trust_radius: self.trust_radius.unwrap_or(d.trust_radius),
            initial_hessian,
            trust_update,
            coord_system: coord_system.unwrap_or(d.coord_system),
            scf_warm_start: self.scf_warm_start.unwrap_or(d.scf_warm_start),
            restart: d.restart,
        })
    }

    /// [`Self::search_config`] of a periodic search: Cartesian, with an SCF
    /// from the core guess at every step (`periodic_plan` refuses the other
    /// spellings of both).
    pub fn periodic_search_config(
        &self,
    ) -> Result<ferric_scf::optimize::OptimizeConfig, crate::error::CliError> {
        Ok(ferric_scf::optimize::OptimizeConfig {
            coord_system: ferric_scf::optimize::CoordSystem::Cartesian,
            scf_warm_start: false,
            ..self.search_config()?
        })
    }

    /// The `initial_hessian` and `trust_update` keys, parsed.
    ///
    /// # Errors
    ///
    /// The parser's message, as `error in [optimize]: ...`, on a bad value.
    pub fn search_options(
        &self,
    ) -> Result<
        (
            Option<ferric_scf::optimize::InitialHessian>,
            ferric_scf::optimize::TrustUpdate,
        ),
        crate::error::CliError,
    > {
        let err = |e: String| crate::error::CliError::verbatim(format!("error in [optimize]: {e}"));
        let ih = self
            .initial_hessian
            .as_deref()
            .map(parse_initial_hessian)
            .transpose()
            .map_err(err)?;
        let tu = self
            .trust_update
            .as_deref()
            .map(parse_trust_update)
            .transpose()
            .map_err(err)?
            .unwrap_or_default();
        Ok((ih, tu))
    }
}

/// Parse the `[optimize] coordinates` key into a
/// [`CoordSystem`](ferric_scf::optimize::CoordSystem).
///
/// Strict by design — see [`OptimizeCfg::coordinates`].
///
/// # Errors
///
/// Returns a message naming the accepted values if `s` is not one of them.
pub fn parse_coord_system(s: &str) -> Result<ferric_scf::optimize::CoordSystem, String> {
    ferric_scf::optimize::CoordSystem::parse_config_str(s)
        .map_err(|e| e.replacen("coordinates", "[optimize] coordinates", 1))
}

/// `[frequencies]` — harmonic vibrational frequencies (`method.task =
/// "frequencies"`): the analytic RHF, UHF, ROHF or closed-shell Kohn-Sham
/// Hessian where it applies, otherwise a finite difference of the ANALYTIC
/// gradient.
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct FrequenciesCfg {
    /// `"auto"` (default): analytic Hessian for RHF (closed shell), UHF (any
    /// multiplicity) or ROHF with exact J/K (RHF, UHF and ROHF also with RI-J
    /// and/or RI-K) and a basis up to f functions (RHF
    /// and UHF also with optional external charges or field; an ECP is analytic
    /// for all three, with RI-J/RI-K too, but not together with an external
    /// potential on the fitted routes); for RKS and UKS the
    /// `"analytic-moving-grid"` Hessian below wherever it applies; finite
    /// differences otherwise (always for ROKS, meta-GGA, VV10,
    /// range-separated hybrids, external potentials with a functional and
    /// `[dft] dispersion = "mbd"`), whatever the system's size. An error
    /// raised by an analytic path after the SCF
    /// (a stored-versus-rebuilt Fock mismatch, a non-converged or
    /// non-positive-curvature response, a very large first-order rotation) is
    /// returned, never retried with finite differences; a loose
    /// `density_conv` can trigger the Fock check. `"analytic"`: error if the Hartree-Fock analytic Hessian does
    /// not apply (it never covers Kohn-Sham). `"fd"`: always finite differences.
    /// `"analytic-moving-grid"`: the
    /// analytic closed-shell KS Hessian on the production (moving) grid, Becke
    /// weight response included, i.e. the Hessian of the surface the KS
    /// gradient differentiates. `method.kind = "ksdft"` (or `rhf` with a
    /// functional) on a closed shell, LDA/GGA pure or global hybrid, exact or
    /// RI-J/RI-K; refused before the SCF for Hartree-Fock, UKS/ROKS, meta-GGA,
    /// VV10, range-separated hybrids, ECPs, external potentials, `[dft]
    /// grid_prune` and `[dft] dispersion`.
    pub hessian: Option<String>,
    /// Central-difference displacement in Bohr, finite-difference Hessians only.
    ///
    /// This is a genuine accuracy knob and the wrong value degrades silently:
    /// too large adds truncation error, too small amplifies SCF noise. The
    /// printed `Hessian asymmetry` is the diagnostic — it is zero in exact
    /// arithmetic, so a large value means `delta` or the SCF thresholds are
    /// badly chosen for the system.
    pub delta: Option<f64>,
    /// Finite-difference Hessians: start every displaced SCF from the
    /// undisplaced reference geometry's converged orbitals
    /// (`FrequencyConfig::scf_warm_start`; anchored at the reference, never
    /// chained from the previous displacement). Default `false` (opt-in): at
    /// equal `[scf] density_conv` the warm Hessian is noisier, so pair `true`
    /// with a ~100x tighter `density_conv`. No effect on an analytic Hessian.
    pub scf_warm_start: Option<bool>,
    /// RRHO thermochemistry temperature in K (default 298.15).
    pub temperature: Option<f64>,
    /// RRHO thermochemistry pressure in Pa (default 101325, one atmosphere).
    pub pressure: Option<f64>,
    /// Rotational symmetry number of the RRHO thermochemistry. Omitted: the
    /// proper rotations of the geometry are counted (2 for water, 3 for NH3,
    /// 12 for CH4), with atoms matched within 0.01 Bohr. A value is used as is.
    pub symmetry_number: Option<u32>,
    /// IR intensities (km/mol) from the dipole derivative along each mode:
    /// six extra SCF + gradient evaluations in a field of +-1e-3 a.u.
    /// Default `true` for the SCF kinds (`rhf`, `uhf`, `rohf`, `ksdft`) and
    /// off for the correlated kinds, where `true` is an error (their dipole
    /// derivative is not implemented).
    pub ir_intensities: Option<bool>,
    /// Finite-difference Hessians: keep each completed displaced gradient in
    /// a resume file and reuse the stored ones on a later run: `true` for
    /// `<input stem>.freq-resume.jsonl` beside the input, or a path. Default
    /// off; an error with an explicitly analytic `hessian`. See
    /// `crate::geom_resume`.
    pub resume: Option<crate::geom_resume::ResumeKey>,
}

impl FrequenciesCfg {
    /// `[frequencies] hessian`, `"auto"` by default.
    pub fn hessian_method(&self) -> Result<ferric_scf::frequencies::HessianMethod, String> {
        self.hessian.as_deref().map_or(Ok(Default::default()), |h| {
            ferric_scf::frequencies::HessianMethod::parse_config_str(h)
                .map_err(|e| format!("[frequencies] hessian: {e}"))
        })
    }

    /// `delta` and `scf_warm_start` over
    /// [`FrequencyConfig::default`](ferric_scf::frequencies::FrequencyConfig).
    pub fn stencil_config(&self) -> Result<ferric_scf::frequencies::FrequencyConfig, String> {
        let d = ferric_scf::frequencies::FrequencyConfig::default();
        let delta = self.delta.unwrap_or(d.delta);
        if !(delta.is_finite() && delta > 0.0) {
            return Err(format!(
                "[frequencies] delta must be finite and > 0 (got {delta})"
            ));
        }
        Ok(ferric_scf::frequencies::FrequencyConfig {
            delta,
            scf_warm_start: self.scf_warm_start.unwrap_or(d.scf_warm_start),
            ..d
        })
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

/// `[cc]` — closed-shell CCSD knobs, read by `method.kind = "ccsd"` and
/// `"ccsd(t)"` only (any other kind refuses the section rather than ignoring
/// it). The aux basis and frozen core stay in `[mp2]`, where every correlated
/// kind reads them.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct CcCfg {
    /// Particle-particle ladder route: `"auto"` (default; dense when its
    /// memory plan fits the budget, RI otherwise), `"dense"` or `"ri"`.
    /// See `ferric_cc::CcsdLadder`.
    pub ladder: Option<String>,
    /// Frozen-natural-orbital truncation of the virtual space (`ccsd`,
    /// `ccsd(t)`): keep the MP2 natural virtuals whose spin-summed
    /// occupation is at least this, run CC in that space and add the
    /// ΔMP2 correction. Absent = no truncation (the canonical method).
    /// `0` keeps every virtual (the exact limit). See `ferric_cc::fno`.
    pub fno_threshold: Option<f64>,
    /// FNO truncation by retained occupation: keep the fewest natural
    /// virtuals holding at least this fraction of the total virtual MP2
    /// occupation (`0 < f <= 1`; `1` keeps every virtual). Exclusive with
    /// `fno_threshold`.
    pub fno_retained: Option<f64>,
}

impl CcCfg {
    /// The FNO criterion; a negative, NaN or infinite value, or both keys at
    /// once, is an error, never a clamp.
    pub fn fno(&self) -> Result<Option<ferric_cc::fno::FnoCriterion>, String> {
        use ferric_cc::fno::FnoCriterion;
        match (self.fno_threshold, self.fno_retained) {
            (Some(_), Some(_)) => Err("[cc] fno_threshold and fno_retained are exclusive".into()),
            (Some(t), None) if !(t.is_finite() && t >= 0.0) => Err(format!(
                "[cc] fno_threshold must be a finite number >= 0, got {t}"
            )),
            (None, Some(f)) if !(f.is_finite() && f > 0.0 && f <= 1.0) => {
                Err(format!("[cc] fno_retained must be in (0, 1], got {f}"))
            }
            (Some(t), None) => Ok(Some(FnoCriterion::Occupation(t))),
            (None, Some(f)) => Ok(Some(FnoCriterion::Retained(f))),
            (None, None) => Ok(None),
        }
    }

    /// The parsed ladder; an unknown spelling is an error, never a default.
    pub fn ladder(&self) -> Result<ferric_cc::CcsdLadder, String> {
        match &self.ladder {
            None => Ok(ferric_cc::CcsdLadder::Auto),
            Some(s) => {
                ferric_cc::CcsdLadder::parse_config_str(s).map_err(|e| format!("[cc] ladder: {e}"))
            }
        }
    }
}

/// `[eom]` — the EE-EOM-CCSD singlet eigensolver, read by
/// `method.kind = "eom-ccsd"` only (any other kind refuses the section). The
/// CCSD stage before it reads `[cc]` and `[mp2]` as `ccsd` does.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct EomCfg {
    /// Number of lowest singlet roots. Default 5.
    pub n_roots: Option<usize>,
    /// Davidson residual-norm threshold (Hartree). Default 1e-6.
    pub conv_tol: Option<f64>,
    /// Davidson iteration cap; an unconverged root is an error. Default 100.
    pub max_iter: Option<usize>,
    /// Davidson subspace size before a collapse. Default
    /// `max(n_guess + 10·n_roots, 50)`.
    pub max_space: Option<usize>,
    /// Also report transition dipoles and oscillator strengths (CCSD Lambda
    /// and left eigenvectors). Default false.
    pub properties: Option<bool>,
}

impl EomCfg {
    /// The library config; a zero count or a non-positive tolerance is an
    /// error, never a clamp.
    pub fn to_config(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_cc::eom_ccsd::EomCcsdConfig, String> {
        let d = ferric_cc::eom_ccsd::EomCcsdConfig::default();
        let n_roots = self.n_roots.unwrap_or(d.n_roots);
        if n_roots == 0 {
            return Err("[eom] n_roots must be at least 1".into());
        }
        let conv_tol = self.conv_tol.unwrap_or(d.conv_tol);
        if !(conv_tol.is_finite() && conv_tol > 0.0) {
            return Err(format!("[eom] conv_tol must be positive, got {conv_tol}"));
        }
        let max_iter = self.max_iter.unwrap_or(d.max_iter);
        if max_iter == 0 {
            return Err("[eom] max_iter must be at least 1".into());
        }
        if self.max_space == Some(0) {
            return Err("[eom] max_space must be at least 1".into());
        }
        Ok(ferric_cc::eom_ccsd::EomCcsdConfig {
            n_roots,
            conv_tol,
            max_iter,
            max_space: self.max_space,
            memory_budget_bytes,
            properties: self.properties.unwrap_or(d.properties),
        })
    }
}

/// `[adc2]` — the strict ADC(2) singlet solver, read by
/// `method.kind = "adc2"` only (any other kind refuses the section). The aux
/// basis and the frozen core stay in `[mp2]`.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct Adc2Cfg {
    /// Number of lowest singlet roots. Default 5.
    pub n_roots: Option<usize>,
    /// Davidson residual-norm threshold (Hartree). Default 1e-6.
    pub conv_tol: Option<f64>,
    /// Newton threshold on the change of a root's energy (Hartree). Default
    /// 1e-8.
    pub omega_tol: Option<f64>,
    /// Davidson iteration cap per Newton step. Default 100.
    pub max_iter: Option<usize>,
    /// Newton iteration cap per root; an unconverged root is an error.
    /// Default 30.
    pub max_newton: Option<usize>,
    /// Davidson subspace size before a collapse. Default
    /// `max(n_guess + 10·n_roots, 50)`.
    pub max_space: Option<usize>,
}

impl Adc2Cfg {
    /// The library config; a zero count or a non-positive tolerance is an
    /// error, never a clamp.
    pub fn to_config(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_cc::adc2::Adc2Config, String> {
        let d = ferric_cc::adc2::Adc2Config::default();
        let count = |key: &str, set: Option<usize>, default: usize| match set {
            Some(0) => Err(format!("[adc2] {key} must be at least 1")),
            _ => Ok(set.unwrap_or(default)),
        };
        let positive = |key: &str, set: Option<f64>, default: f64| match set {
            Some(x) if !(x.is_finite() && x > 0.0) => {
                Err(format!("[adc2] {key} must be positive, got {x}"))
            }
            _ => Ok(set.unwrap_or(default)),
        };
        Ok(ferric_cc::adc2::Adc2Config {
            n_roots: count("n_roots", self.n_roots, d.n_roots)?,
            conv_tol: positive("conv_tol", self.conv_tol, d.conv_tol)?,
            omega_tol: positive("omega_tol", self.omega_tol, d.omega_tol)?,
            max_iter: count("max_iter", self.max_iter, d.max_iter)?,
            max_newton: count("max_newton", self.max_newton, d.max_newton)?,
            max_space: self
                .max_space
                .map(|n| count("max_space", Some(n), n))
                .transpose()?,
            memory_budget_bytes,
        })
    }
}

/// `Serialize` is derived for one reason: [`Mp2Cfg::set_keys`] reads the
/// keys a file actually set from serde's own field table, so the
/// "\[mp2\] key the selected method does not read" refusal of the local
/// correlation path cannot drift from the struct (a hand-kept list would).
#[derive(Deserialize, Serialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct Mp2Cfg {
    /// `[mp2] auxbasis`: bundled RI auxiliary basis for the correlated
    /// methods. Default: the set matched to the orbital basis
    /// (`ferric_scf::scf_jk::defaults::omitted_ri_aux`), or `cc-pvdz-ri`
    /// with a warning where there is none.
    pub auxbasis: Option<String>,
    /// Core orbitals excluded from the correlation treatment: an explicit
    /// count, or `"auto"` for the standard small-core count of this molecule.
    /// Default 0 (all-electron correlation). See `FrozenCore`.
    ///
    /// Shared by the whole MP2 family AND by the CC/double-hybrid methods,
    /// which read this key rather than defining one of their own.
    #[serde(default, skip_serializing)]
    pub frozen_core: FrozenCore,
    // NOTE: `orbital_optimize` used to live here behind `#[allow(dead_code)]`.
    // Nothing ever read it — orbital optimization is selected with
    // `method.kind = "oo-rimp2"`. Setting it did nothing, which silently gave
    // plain RI-MP2 to anyone who expected OO-RI-MP2. Removed rather than wired
    // up: `kind` is already the selector, and with `deny_unknown_fields` the
    // stale key now errors instead of lying.
    /// Range-separation parameter ω in Å⁻¹ (for att-rimp2 and rs-mp2-rpa). Default 0.420.
    pub omega: Option<f64>,
    /// LinLCCD (`kind = "linlccd"`) ladder variant — part of the METHOD, so
    /// it applies to the exact and the local (`[local]`) run alike: `"hh"`
    /// (default, LinLCCD(hh)), `"drivers-only"` (no ladder — reproduces
    /// RI-MP2), or `"full"` (hh + pp ladders, CCD-like VVVV memory). Unknown
    /// values are a hard error ([`Mp2Cfg::linlccd_variant`]), and so is the
    /// key on any other kind.
    pub linlccd_variant: Option<String>,
    /// LinLCCD (`kind = "linlccd"`) integrals: `"ri"` (default, the
    /// closed-shell spin-adapted RI solver under `[mp2] auxbasis`) or
    /// `"exact"` (exact four-centre integrals in spin orbitals, the
    /// reference route; reads no aux basis and has no `[local]` form).
    /// Unknown values are a hard error ([`Mp2Cfg::linlccd_integrals`]), and
    /// so is the key on any other kind.
    pub linlccd_integrals: Option<String>,
    /// κ-regularized MP2 (Lee/Head-Gordon JCTC 2018) for `kind = "rimp2"`:
    /// damps every amplitude by (1 − e^{−κΔ})², κ in inverse Hartree
    /// (κ→∞ recovers plain MP2; the paper's recommended value is ~1.45).
    /// Omitted = plain MP2, byte-identical code path. Validated finite/>0
    /// at the library boundary.
    pub kappa: Option<f64>,
    /// Open-shell reference of the exact `kind = "rimp2"` energy: `"uhf"`
    /// (default) or `"rohf"` (any case). ROHF-MP2 runs on the per-spin
    /// semicanonical orbitals and adds the singles energy
    /// `Σ_σ Σ_ia |f_ia|²/(ε_i − ε_a)`, printed apart from the doubles. An
    /// error on a closed-shell molecule, another kind or another task. Same
    /// as the Python `run_rimp2(reference=)`.
    pub reference: Option<String>,
    /// SCS opposite-spin scaling coefficient.
    pub c_os: Option<f64>,
    /// SCS same-spin scaling coefficient.
    pub c_ss: Option<f64>,
    /// Number of Laplace quadrature points (for laplace-mp2 and laplace-sos-mp2).
    /// Must be one of {3, 5, 7} — `LaplaceQuadrature::new` hard-errors otherwise
    /// rather than silently capping.
    pub n_quad: Option<usize>,
    /// Laplace SOS-MP2 algebra (for `method.kind = "laplace-sos-mp2"`):
    ///
    ///   "mo" (default) — τ-weighted `(P|ia)` amplitudes, `J = B(t)B(t)ᵀ`.
    ///   "ao"           — occupied/virtual pseudo-densities; no MO transform
    ///                    inside the quadrature loop.
    ///   "ao-sparse"    — "ao" with the pseudo-densities restricted to
    ///                    Boys-orbital AO domains; needs `domain_cutoff_bohr`.
    ///                    The cutoff changes the energy only, not the cost.
    ///   "local"        — Boys LMOs x VV-HV localized virtuals; each LMO keeps
    ///                    the virtuals within `domain_cutoff_bohr`. The radius
    ///                    sets the size of the dense Gram GEMM (approximate).
    ///
    /// "mo" and "ao" compute the SAME quantity and agree to round-off (asserted
    /// in `ferric-mp2`'s tests). The AO path is the correctness reference for
    /// the pseudo-density limit — it is dense here, so selecting it is NOT a
    /// scaling win. "ao-sparse" is the one approximate variant; see
    /// `domain_cutoff_bohr` below. Unknown values are a hard error
    /// (`SosFormulation::parse_config_str`).
    ///
    /// Distinct from `formulation`, which selects the rs-mp2-rpa long-range correction.
    pub sos_formulation: Option<String>,
    /// Domain radius in **Bohr** for `sos_formulation = "ao-sparse"` or `"local"`.
    ///
    /// Required by those two formulations and REJECTED by the exact ones —
    /// there is no safe default (the right radius is system- and
    /// basis-dependent) and silently ignoring it on an exact path would run a
    /// different method than the one configured.
    ///
    /// Both are APPROXIMATE and converge to the exact energy as the radius
    /// grows: "ao-sparse" discards AO pairs outside every Boys-orbital domain,
    /// "local" discards localized virtuals farther than the radius from each
    /// Boys orbital.
    pub domain_cutoff_bohr: Option<f64>,
    /// SR-MP2 + LR-RPA formulation (for rs-mp2-rpa):
    ///
    ///   "lr-rings"      (default) — MP2 + LR rings: E_MP2\[Coulomb\] + (E_dRPA\[erf\] − 2·E_OS\[erf\]).
    ///                   Pure-LR rings; mixed SR×LR rings dropped. Cost: 1 dRPA\[erf\] call.
    ///
    ///   "mixed-rings"   — MP2 + LR + mixed rings: E_MP2\[Coulomb\] + ΔdRPA\[Coulomb\] − ΔdRPA\[erfc\].
    ///                   Screens all rings (ΔdRPA\[Coulomb\]), un-screens pure-SR rings
    ///                   (−ΔdRPA\[erfc\]). Adds all mixed SR×LR rings. Cost: 2 dRPA calls.
    ///
    /// Both formulations have the same exact limits: ω→0 ⇒ plain MP2; ω→∞ ⇒ MP2+ΔdRPA\[Coulomb\].
    /// "delta-lr" and "coupled-rings", the earlier names, select the same two.
    pub formulation: Option<String>,
    /// SR-MP2 + LR-RPA range-separation kernel (for rs-mp2-rpa):
    ///
    ///   "erf"  (default) — LR=erf(ωr)/r, SR=erfc(ωr)/r, parameterized by `omega` (Å⁻¹).
    ///   "both"           — `omega_scan` (erf) and `r0_sweep` (terf) in one run: one
    ///                      SCF and one Coulomb stage for both scans.
    ///   "terf"           — tempered Dutoi/Goldey split: LR=terf(r,r0)/r, SR=terfc(r,r0)/r
    ///                      with terf+terfc=Coulomb exactly; parameterized by `r0` (Å).
    ///                      When "terf", `omega` is IGNORED (ω=1/(r0·√2) is derived).
    ///
    /// Same split identity ⇒ same exact limits as erf; only the attenuator SHAPE
    /// differs. terf needs the interpolation tables (FERRIC_TERF_TABLE_DIR).
    pub attenuator: Option<String>,
    /// Range-separation length r0 in **Å**, used ONLY when `attenuator = "terf"`.
    /// The single tempered-split knob; ω is derived (ω = 1/(r0·√2), computed in
    /// Bohr internally — this field is converted Å→Bohr at the CLI boundary,
    /// same convention as `r0_bonded`/`r0_nonbonded` below). Default 1.6828 Å
    /// (= 3.18 Bohr) ⇒ ω ≈ 0.42 Å⁻¹ (the erf operating point). Ignored for erf.
    /// FIXED 2026-07-21: this field used to be Bohr, inconsistent with every
    /// other r0-shaped field in this struct (`r0_bonded`/`r0_nonbonded` below
    /// were always Å) — the mismatch directly caused a unit-conversion bug in
    /// benchmarks/grid/run_grid.py (an Å value fed through a Bohr-assuming
    /// formula, off by a factor of ~1.89).
    pub r0: Option<f64>,
    /// rs-mp2-rpa with `attenuator = "terf"` only: decouple the terf/terfc seam
    /// sharpness ω (**Å⁻¹**) from `r0`. Omitted = the Dutoi curvature link
    /// ω = 1/(r0·√2) (byte-identical to a run without the key). Converted to
    /// Bohr⁻¹ at the CLI boundary, same convention as `omega` and the Python
    /// `run_rs_mp2_rpa(terf_omega=)` kwarg. Must be finite and > 0; an error on
    /// any other kind or attenuator.
    pub terf_omega: Option<f64>,
    /// Sweep several `r0` values (**Å**) in ONE job, reusing a single SCF.
    ///
    /// Only meaningful with `attenuator = "terf"`. When set, `r0` is ignored
    /// and the correlation stage is evaluated once per listed r0, printing a
    /// full result block per point. Values are sorted and de-duplicated.
    ///
    /// This exists because the SCF dominates a single-r0 job at aug-cc-pVQZ:
    /// amortizing it across N points makes an N-point scan roughly N times
    /// cheaper than N separate runs (measured ~5x for a 5-point scan, which is
    /// the difference between a ~4 h and a ~20 h A24 sweep).
    ///
    /// HISTORY worth knowing: an equivalent field existed uncommitted during
    /// the 2026-07-22/23 production sweeps and was lost, which left committed
    /// output data that no committed code could regenerate. That is why this is
    /// a real config field with a regression test rather than a local patch.
    pub r0_sweep: Option<Vec<f64>>,
    /// Evaluate several ω (**Å⁻¹**) in ONE `rs-mp2-rpa` job: the Coulomb pieces
    /// (MP2 and, for `mixed-rings`, the Coulomb dRPA) are built once and each ω adds only
    /// its erf/erfc stage. Exclusive with `omega`, `r0_sweep` and `terf_omega`.
    /// With `attenuator = "terf"` each value is the decoupled seam sharpness
    /// (`terf_omega`) at the fixed `r0`. A result block is printed per
    /// (ω, formulation), ω-major in the order given.
    pub omega_scan: Option<Vec<f64>>,
    /// Several `rs-mp2-rpa` formulations (`"lr-rings"`, `"mixed-rings"`) in
    /// one job; exclusive with `formulation`. Pairs with `omega_scan` or runs
    /// alone at the single `omega`.
    pub formulations: Option<Vec<String>>,
    /// `rs-mp2-rpa` only: which dRPA rings to compute. `"needed"` (default) runs
    /// only the rings the formulations read; `"all"` also runs the Coulomb dRPA
    /// for `lr-rings` and the SR/LR rings for `mixed-rings`, so plain dRPA, the attenuated MP2 and
    /// both formulations come from ONE run (one SCF, one Coulomb stage). The
    /// per-range block printed after the usual lines carries every ring.
    pub rings: Option<String>,
    /// `rs-mp2-rpa`, formulation `"lr-rings"`: compute the long-range numbers
    /// (its dRPA and the second order subtracted from it) in the shells of the
    /// RI set that the long-range interaction needs, to this threshold
    /// (between 0 and 1; a smaller value keeps more). The Coulomb and
    /// short-range MP2 keep the full set. Omitted: the full set everywhere.
    pub lr_aux_threshold: Option<f64>,
    /// `rs-mp2-rpa`, `lr_aux_threshold` set: fit the occupied coefficients of the
    /// long range locally, `[inner, outer]` in Å (whole shells within `inner` of the
    /// orbital's centre, none beyond `outer`). The erf long range and a closed shell only.
    /// With `lr_propagator` the long-range part is faster for straight chains beyond about 24
    /// carbons. Omitted: the global fit.
    pub lr_local_fit: Option<Vec<f64>>,
    /// `rs-mp2-rpa`, with `lr_local_fit`: the long-range dRPA by imaginary time with the
    /// occupied propagator faded over `[inner, outer]` in Å (the local response). Needs
    /// `lr_local_fit`; `[rpa] trunc_thresh` above zero is refused with it (the response does
    /// not truncate). Omitted: the dense response.
    pub lr_propagator: Option<Vec<f64>>,
    /// `drpa` without `[local]`: how the one full-rank energy is evaluated. `"log-det"`
    /// (default), `"laplace"` / `"laplace:N"` (N = 3, 5, 7), `"imaginary-time"` or `"plasmon"`
    /// (small molecules).
    pub rpa_route: Option<String>,
    /// `drpa`, `rpa_route = "imaginary-time"`: fit each localized occupied on the auxiliary
    /// shells near it, `[inner, outer]` in Å. An approximation. Omitted: the global fit.
    pub rpa_local_fit: Option<Vec<f64>>,
    /// `drpa`, with `rpa_local_fit`: fade the occupied propagator over `[inner, outer]` in Å. An
    /// approximation. Omitted: every pair of occupieds.
    pub rpa_propagator: Option<Vec<f64>>,
    /// Bonded (shorter-range) terfc cutoff **r0(1)** in **Å**, used ONLY by
    /// `method.kind = "scs-mp2-2terfc"`. Omitted: 0.75 Å for aug-cc-pVTZ (the
    /// SCS-MP2(2terfc, aTZ) fit, J. Phys. Chem. B 118, 6519 (2014)); any other
    /// basis needs both r0 set (`ferric_mp2::terfc_r0::resolve_scs_2terfc`).
    /// Requires the terfc interpolation tables (`FERRIC_TERF_TABLE_DIR`).
    pub r0_bonded: Option<f64>,
    /// Non-bonded (longer-range) terfc cutoff **r0(2)** in **Å**, used ONLY by
    /// `method.kind = "scs-mp2-2terfc"`. Must be > `r0_bonded`. Omitted: 1.05 Å
    /// for aug-cc-pVTZ only (the aTZ fit). Requires the terfc interpolation tables
    /// (`FERRIC_TERF_TABLE_DIR`).
    pub r0_nonbonded: Option<f64>,

    // ---- MP2-V (`method.kind = "mp2-v"`) -----------------------------------
    // Attenuated MP2 + damped VV10, Goldey/Belzunces/Head-Gordon JCTC 11, 4159
    // (2015). These knobs are deliberately NOT the generic `r0`/`attenuator`
    // fields above: those two belong to `rs-mp2-rpa`, carry different defaults
    // (r0 = 1.6828 Å, attenuator = "erf") and a different meaning for
    // `attenuator` ("erf"/"terf", the *splitter*, vs MP2-V's "terfc"/"erfc",
    // the *short-range operator*). Sharing them would make one TOML key mean
    // two things depending on `method.kind`, which the config-honesty
    // convention forbids.
    /// MP2-V range-separation length r₀ in **Å**. Shared by BOTH halves of
    /// MP2-V: it sets the MP2 attenuation operator AND the VV10 damping factor
    /// `1 − terfc(R, r₀)²` (paper Eq. 11 + p. 4161, "the r0 parameter is shared
    /// with the attenuated short-range MP2 part"). Default **1.00 Å**, the
    /// published MP2-V(terfc, aTZ) value (Table 1 RMSD minimum).
    ///
    /// `b` is NOT independently tunable from this — Table 1's valley runs
    /// (0.85, 8.0) → (1.10, 14.5). Move `mp2v_b` with it or you leave the
    /// fitted valley silently.
    pub mp2v_r0: Option<f64>,
    /// VV10 damping parameter `b`. Default **11.0** (Table 1, the r₀ = 1.00 Å
    /// row). See `mp2v_r0` — these two are correlated, not independent.
    pub mp2v_b: Option<f64>,
    /// VV10 long-range correlation parameter `C`. Default **0.0089** — the
    /// paper FIXED this at the LC-VV10 value rather than fitting it (§3), so
    /// changing it leaves the published parameterization entirely.
    pub mp2v_c: Option<f64>,
    /// Short-range attenuator on the MP2 correlation operator:
    ///
    ///   "terfc" (default) — the published operator (Dutoi/Goldey tempered
    ///                       erfc). Requires the interpolation tables
    ///                       (`FERRIC_TERF_TABLE_DIR`).
    ///   "erfc"            — `erfc(ωr)/r` with ω = 1/(r₀√2). Table-free
    ///                       CONTROL only; the fitted (r₀, b, C) do NOT
    ///                       transfer to it (different tail at matched r₀).
    ///
    /// Unknown values are a hard error.
    pub mp2v_attenuator: Option<String>,
    /// Decoupled terfc seam sharpness ω in **Å⁻¹** (2026-08 modernization;
    /// `Operator::terfc_with_omega`). Omitted = the Dutoi curvature link
    /// ω = 1/(r₀√2), which is the published method and byte-identical to the
    /// pre-decoupling behavior. When set, the SAME (r₀, ω) reaches BOTH halves
    /// of Eq. 11 in lockstep — the MP2 attenuator and the VV10 damping factor
    /// (the library derives the damping's ω from this, so the halves cannot
    /// silently diverge). Terfc-attenuator only: combining it with
    /// `mp2v_attenuator = "erfc"` is a hard error. The published (r₀, b, C)
    /// were fitted at the LINKED width, so any decoupled-ω run is
    /// unparameterized extrapolation until b is refit.
    pub mp2v_omega: Option<f64>,
    /// VV10 short-range damping:
    ///
    ///   "terfc" (default) — `1 − terfc(R, r₀)²`, the published Eq. 11 form,
    ///                       sharing `mp2v_r0`.
    ///   "none"            — bare (ωB97X-V-style) VV10. **NOT the published
    ///                       method**: it double-counts the short-range
    ///                       correlation attenuated MP2 already carries.
    ///                       Offered only so that double-counting is
    ///                       measurable.
    ///
    /// Unknown values are a hard error.
    pub mp2v_vv10_damping: Option<String>,
    /// Radial points in the VV10 nonlocal-correlation grid. Default 50 (ferric's
    /// own NLC grid shape, the same one `ferric_scf`'s KS drivers pass for
    /// HSE06-V). The paper used SG-1, which ferric does not have — a documented
    /// convention mismatch, not a silent one.
    pub mp2v_nlc_n_radial: Option<usize>,
    /// Angular points in the VV10 nonlocal-correlation grid. Default 50.
    /// (Unpruned; `AtomicGridConfig::prune` is deliberately not exposed here
    /// because pruning hard-errors at `n_angular = 50`.)
    pub mp2v_nlc_n_angular: Option<usize>,

    // ---- OO-RI-MP2 (`method.kind = "oo-rimp2"`) ----------------------------
    // Orbital-rotation loop knobs, applied to BOTH the closed-shell
    // (`OoRiMp2Config`) and the open-shell UHF-reference (`UOoRiMp2Config`)
    // paths. Omitted = the library default, which is the same for both. Same
    // four knobs as the Python `run_oo_rimp2(max_iter=, grad_conv=,
    // level_shift=, diis_size=)` kwargs; an error on any other kind.
    /// Maximum orbital-optimization iterations (≥ 1). Default 100.
    pub oo_max_iter: Option<usize>,
    /// Convergence threshold on the orbital-gradient norm (finite, > 0).
    /// Default 1e-4.
    pub oo_grad_conv: Option<f64>,
    /// Level shift (Hartree) on the approximate diagonal orbital Hessian
    /// (finite, ≥ 0). Default 0.1.
    pub oo_level_shift: Option<f64>,
    /// DIIS subspace size for the orbital rotations (≥ 1). Default 6.
    pub oo_diis_size: Option<usize>,

    // ---- att-rimp2 (`method.kind = "att-rimp2"`) ---------------------------
    // Own keys rather than the rs-mp2-rpa `attenuator`/`r0`, for the same
    // reason as the `mp2v_*` block above: there `attenuator` names the range
    // SPLIT ("erf"/"terf") and `r0` defaults to 1.6828 Å; here the operator is
    // the short-range one and the terfc r0 defaults per basis (`ferric_mp2::terfc_r0`). One key must
    // not mean two things depending on `method.kind`.
    /// Short-range operator on the att-rimp2 MP2 correlation (see
    /// `AttRimp2Op`; the SCF stays full Coulomb):
    ///
    ///   "erfc"  (default) — erfc(ωr)/r at ω = `omega` (Å⁻¹).
    ///   "terfc"           — the exact tempered erfc terfc(r, `att_r0`)/r,
    ///                       as the Python `run_terfc_rimp2`. Needs
    ///                       FERRIC_TERF_TABLE_DIR.
    ///
    /// Case-insensitive; anything else is an error, and so is the key on any
    /// kind other than att-rimp2.
    pub att_operator: Option<String>,
    /// terfc cutoff r0 in **Å** for `att_operator = "terfc"` (omitted: the
    /// basis-aware table default of `ferric_mp2::terfc_r0`, e.g. 1.35 for
    /// aug-cc-pVTZ, 1.05 for aug-cc-pVDZ; an untabulated basis is an error).
    /// Must be finite and > 0; an error with the erfc operator.
    pub att_r0: Option<f64>,
    /// Decoupled terfc seam sharpness ω in **Å⁻¹** for
    /// `att_operator = "terfc"` (`Operator::terfc_with_omega`, the same
    /// decoupling as `mp2v_omega`). Omitted = the Dutoi curvature link
    /// ω = 1/(r₀√2) (byte-identical to a run without the key). The sharp
    /// setting measured sparser integrals at r₀ω = 4. Must be finite and
    /// > 0; an error with the erfc operator (use `omega` there).
    pub att_omega: Option<f64>,
    /// Pivoted-Cholesky truncation of the Laplace pseudo-densities for the
    /// omega-RI-CDD route of `laplace-mp2` / `laplace-sos-mp2` (setting it,
    /// or `[ri] metric = "erfc"`, selects that route). `0` (the value
    /// when only `[ri]` is written) keeps every pseudo-MO above roundoff
    /// and equals the MO Laplace energy. Must be finite and >= 0.
    pub cdd_tol: Option<f64>,
    /// Schwarz-type virtual screen of the omega-RI-CDD exchange term
    /// (Glasbrenner, Graf, Ochsenfeld JCTC 16, 6856 (2020): theta_schwarz,
    /// paper value 1e-9). `laplace-mp2` only (SOS-MP2 has no exchange
    /// term). Omitted = 0 = nothing screened. Must be finite and >= 0.
    pub cdd_schwarz_thresh: Option<f64>,
    /// Occupied-pair prescreen of the omega-RI-CDD exchange term (the
    /// paper's theta_ij, value 1e-6). `laplace-mp2` only. Omitted = 0 =
    /// every pair kept. Must be finite and >= 0.
    pub cdd_pair_thresh: Option<f64>,
}

/// The short-range operator `method.kind = "att-rimp2"` attenuates the MP2
/// correlation with (`[mp2] att_operator`). The SCF stays full Coulomb.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttRimp2Op {
    /// `erfc(ωr)/r` at `ω = [mp2] omega` (Å⁻¹, default 0.420):
    /// `ferric_mp2::attenuated::attenuated_ri_mp2`.
    Erfc,
    /// The exact tempered erfc `terfc(r, r0)/r` at `r0 = [mp2] att_r0` (Å,
    /// basis-aware default): `ri_mp2` with `Operator::terfc`, as in the Python
    /// `run_terfc_rimp2`.
    Terfc,
}

/// A `[inner, outer]` key of `[mp2]`, in Å.
fn mp2_window(key: &str, v: &Option<Vec<f64>>) -> Result<Option<(f64, f64)>, String> {
    match v.as_deref() {
        None => Ok(None),
        Some(&[a, b]) => Ok(Some((a, b))),
        Some(_) => Err(format!(
            "[mp2] {key} takes two numbers, [inner, outer] in Å"
        )),
    }
}

impl Mp2Cfg {
    /// `[mp2] omega`, Å⁻¹ (default 0.420).
    pub fn omega_per_angstrom(&self) -> f64 {
        self.omega.unwrap_or(DEFAULT_OMEGA_PER_ANGSTROM)
    }

    /// `[mp2] n_quad`, the Laplace points (default 7).
    pub fn laplace_points(&self) -> usize {
        self.n_quad.unwrap_or(DEFAULT_LAPLACE_POINTS)
    }

    /// The `rs-mp2-rpa` formulations of the run: `[mp2] formulations`, or the
    /// single `formulation` (default `"lr-rings"`). Never empty: an
    /// empty list and an unknown name are errors.
    pub fn rs_formulations(&self) -> Result<Vec<ferric_rpa::RsMp2RpaFormulation>, String> {
        use ferric_rpa::RsMp2RpaFormulation as Form;
        let parse = |key: &str, f: &str| Form::parse(f).map_err(|e| format!("[mp2] {key}: {e}"));
        match (&self.formulations, &self.formulation) {
            (Some(fs), _) if fs.is_empty() => {
                Err("[mp2] formulations must not be empty".to_string())
            }
            (Some(fs), _) => fs.iter().map(|f| parse("formulations", f)).collect(),
            (None, Some(f)) => Ok(vec![parse("formulation", f)?]),
            (None, None) => Ok(vec![Form::default()]),
        }
    }

    /// `[mp2] attenuator` as written (default `"erf"`).
    pub fn attenuator_name(&self) -> &str {
        self.attenuator.as_deref().unwrap_or("erf")
    }

    /// `[mp2] attenuator = "both"`: an erf omega_scan and a terf r0_sweep in
    /// one rs-mp2-rpa run.
    fn is_both_attenuator(&self) -> bool {
        self.attenuator.as_deref() == Some("both")
    }

    /// `attenuator = "both"` needs both of its point lists.
    fn validate_both_attenuator(&self) -> Result<(), String> {
        if self.is_both_attenuator() && (self.omega_scan.is_none() || self.r0_sweep.is_none()) {
            return Err(
                "[mp2] attenuator = \"both\" needs omega_scan (erf ω, Å⁻¹) and \
                        r0_sweep (terf r0, Å)"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// `[mp2] omega_scan` / `formulations` (rs-mp2-rpa multi-point run): read by
    /// `method.kind = "rs-mp2-rpa"` only, and exclusive with the single-point
    /// keys they replace. Unknown names, duplicates, empty lists and
    /// non-positive ω are errors, never silently dropped.
    pub fn validate_rs_scan_keys(&self, kind: &str) -> Result<(), String> {
        self.validate_both_attenuator()?;
        if self.omega_scan.is_none() && self.formulations.is_none() {
            return Ok(());
        }
        if kind != "rs-mp2-rpa" {
            return Err(format!(
                "[mp2] omega_scan / formulations are read by method.kind = \"rs-mp2-rpa\" \
                 only; kind = \"{kind}\" would silently ignore them"
            ));
        }
        if let Some(ws) = &self.omega_scan {
            if ws.is_empty() || ws.iter().any(|w| !(w.is_finite() && *w > 0.0)) {
                return Err(format!(
                    "[mp2] omega_scan must be a non-empty list of finite ω > 0 (Å⁻¹), got {ws:?}"
                ));
            }
            // attenuator = "both": omega_scan is the erf scan and r0_sweep the
            // terf scan of one combined run.
            for (key, set) in [
                ("omega", self.omega.is_some()),
                (
                    "r0_sweep",
                    self.r0_sweep.is_some() && !self.is_both_attenuator(),
                ),
                ("terf_omega", self.terf_omega.is_some()),
            ] {
                if set {
                    return Err(format!(
                        "[mp2] omega_scan and {key} are mutually exclusive (omega_scan \
                         replaces the single ω; with attenuator = \"terf\" its values \
                         are the seam sharpness at the fixed r0)"
                    ));
                }
            }
        }
        if self.formulations.is_some() {
            if self.formulation.is_some() {
                return Err("[mp2] formulations and formulation are mutually exclusive".to_string());
            }
            let forms = self.rs_formulations()?;
            for (i, f) in forms.iter().enumerate() {
                if forms[..i].contains(f) {
                    return Err(format!("[mp2] formulations lists \"{}\" twice", f.name()));
                }
            }
        }
        Ok(())
    }

    /// `[mp2] rings`: read by `method.kind = "rs-mp2-rpa"` only; `"needed"` or
    /// `"all"`.
    pub fn validate_rs_rings(&self, kind: &str) -> Result<(), String> {
        let Some(r) = &self.rings else {
            return Ok(());
        };
        if kind != "rs-mp2-rpa" {
            return Err(format!(
                "[mp2] rings is read by method.kind = \"rs-mp2-rpa\" only; \
                 kind = \"{kind}\" would silently ignore it"
            ));
        }
        match r.as_str() {
            "needed" | "all" => Ok(()),
            other => Err(format!(
                "[mp2] rings: unknown \"{other}\"; expected \"needed\" or \"all\""
            )),
        }
    }

    /// What `[local] subtraction = "matched"` does not run, by key.
    fn validate_matched_subtraction(&self) -> Result<(), String> {
        let bad = if self.rs_formulations()? != [ferric_rpa::RsMp2RpaFormulation::LrRings] {
            "formulation = \"mixed-rings\": the matched subtraction belongs to \"lr-rings\""
        } else if self.rs_rings() == ferric_rpa::RingSelection::All {
            "rings = \"all\": only the long-range ring is computed"
        } else if self.r0_sweep.is_some() || self.attenuator_name() == "both" {
            "r0_sweep or attenuator = \"both\": one point per run"
        } else {
            return Ok(());
        };
        Err(format!(
            "[local] subtraction = \"matched\" does not take [mp2] {bad}"
        ))
    }

    /// `[mp2] lr_aux_threshold`: read by `method.kind = "rs-mp2-rpa"` with
    /// formulation `"lr-rings"` alone, and a usable threshold.
    pub fn validate_lr_aux(&self, kind: &str) -> Result<(), String> {
        self.lr_local(kind)?;
        let Some(threshold) = self.lr_aux_threshold else {
            return Ok(());
        };
        if kind != "rs-mp2-rpa" {
            return Err(format!(
                "[mp2] lr_aux_threshold is read by method.kind = \"rs-mp2-rpa\" only; \
                 kind = \"{kind}\" would silently ignore it"
            ));
        }
        if self.rs_formulations()? != [ferric_rpa::RsMp2RpaFormulation::LrRings] {
            return Err(
                "[mp2] lr_aux_threshold belongs to formulation \"lr-rings\": \"mixed-rings\" \
                 has no long-range ring to compute in a smaller set"
                    .to_string(),
            );
        }
        ferric_integrals::long_range_aux::check_threshold(threshold)
            .map_err(|e| format!("[mp2] {e}"))
    }

    /// `[mp2] rpa_route` with its windows, checked.
    pub fn full_rank_rpa(
        &self,
    ) -> Result<
        (
            ferric_rpa::rpa_route::RpaRoute,
            ferric_rpa::imaginary_time::ImaginaryTime,
        ),
        String,
    > {
        use ferric_rpa::rpa_route::RpaRoute;
        let route = self
            .rpa_route
            .as_deref()
            .map_or(Ok(RpaRoute::default()), RpaRoute::parse)
            .map_err(|e| format!("[mp2] rpa_route: {e}"))?;
        let windows = ferric_rpa::imaginary_time::ImaginaryTime {
            local_fit: mp2_window("rpa_local_fit", &self.rpa_local_fit)?,
            propagator: mp2_window("rpa_propagator", &self.rpa_propagator)?,
        };
        if route != RpaRoute::ImaginaryTime && windows != Default::default() {
            return Err(format!(
                "[mp2] rpa_local_fit and rpa_propagator are windows of rpa_route = \
                 \"imaginary-time\"; rpa_route = \"{}\" does not read them",
                route.label()
            ));
        }
        windows
            .validate()
            .map_err(|e| format!("[mp2] rpa_local_fit, rpa_propagator: {e}"))?;
        Ok((route, windows))
    }

    /// Whether any of the keys of the local long range is set.
    pub fn lr_local_set(&self) -> bool {
        self.lr_local_fit.is_some() || self.lr_propagator.is_some()
    }

    /// `[mp2] lr_local_fit` and `lr_propagator` as the setting of the run: read by
    /// `rs-mp2-rpa` only, the fit needs `lr_aux_threshold`, the response needs the fit.
    pub fn lr_local(
        &self,
        kind: &str,
    ) -> Result<Option<ferric_rpa::lr_local_fit::LrLocalFit>, String> {
        if !self.lr_local_set() {
            return Ok(None);
        }
        if kind != "rs-mp2-rpa" {
            return Err(format!(
                "[mp2] lr_local_fit and lr_propagator are read by method.kind = \
                 \"rs-mp2-rpa\" only; kind = \"{kind}\" would silently ignore them"
            ));
        }
        let response = mp2_window("lr_propagator", &self.lr_propagator)?
            .map(|propagator| ferric_rpa::lr_local_response::LrLocalResponse { propagator });
        let Some((inner, outer)) = mp2_window("lr_local_fit", &self.lr_local_fit)? else {
            return Err(
                "[mp2] lr_propagator needs lr_local_fit: the local response reads the \
                 local fit"
                    .to_string(),
            );
        };
        if self.lr_aux_threshold.is_none() {
            return Err(
                "[mp2] lr_local_fit is fitted in the small set: set lr_aux_threshold".to_string(),
            );
        }
        let fit = ferric_rpa::lr_local_fit::LrLocalFit {
            inner,
            outer,
            response,
        };
        fit.validate().map_err(|e| format!("[mp2] {e}"))?;
        Ok(Some(fit))
    }

    /// The parsed `[mp2] rings` (validated by [`Mp2Cfg::validate_rs_rings`]).
    pub fn rs_rings(&self) -> ferric_rpa::RingSelection {
        match self.rings.as_deref() {
            Some("all") => ferric_rpa::RingSelection::All,
            _ => ferric_rpa::RingSelection::Needed,
        }
    }

    /// The `att-rimp2` short-range operator (`att_operator`), strictly parsed
    /// and checked against the keys only one operator reads: `att_r0` with
    /// erfc and `omega` with terfc are errors (each would be silently
    /// ignored). The rs-mp2-rpa keys `attenuator`/`r0`/`r0_sweep` are refused
    /// with a pointer to the att-rimp2 keys.
    pub fn att_rimp2_op(&self) -> Result<AttRimp2Op, String> {
        if self.attenuator.is_some() || self.r0.is_some() || self.r0_sweep.is_some() {
            return Err(
                "[mp2] attenuator / r0 / r0_sweep are the rs-mp2-rpa range-split \
                        keys and are not read by method.kind = \"att-rimp2\"; use \
                        att_operator = \"erfc\" | \"terfc\" and att_r0 (Å, terfc only)"
                    .to_string(),
            );
        }
        let op = match self
            .att_operator
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("erfc") => AttRimp2Op::Erfc,
            Some("terfc") => AttRimp2Op::Terfc,
            Some(other) => {
                return Err(format!(
                    "[mp2] att_operator: unknown value \"{other}\"; expected \"erfc\" \
                     (default) or \"terfc\""
                ))
            }
        };
        self.check_att_key_combination(op).map(|()| op)
    }

    /// Refuse the att-rimp2 key combinations that would be silently ignored
    /// (or are out of range) for the already-parsed operator.
    fn check_att_key_combination(&self, op: AttRimp2Op) -> Result<(), String> {
        match (op, self.att_r0) {
            (AttRimp2Op::Erfc, _) if self.att_omega.is_some() => Err(
                "[mp2] att_omega is the decoupled terfc seam sharpness and is not read by \
                 att-rimp2's default erfc operator (whose sharpness is omega); set \
                 att_operator = \"terfc\" or remove att_omega"
                    .to_string(),
            ),
            (AttRimp2Op::Terfc, _)
                if self.att_omega.is_some_and(|w| !(w.is_finite() && w > 0.0)) =>
            {
                Err(format!(
                    "[mp2] att_omega must be finite and > 0 (Å⁻¹), got {}",
                    self.att_omega.unwrap_or(f64::NAN)
                ))
            }
            (AttRimp2Op::Erfc, Some(_)) => Err(
                "[mp2] att_r0 is the terfc cutoff and is not read by att-rimp2's default \
                 erfc operator (which uses omega); set att_operator = \"terfc\" or remove \
                 att_r0"
                    .to_string(),
            ),
            (AttRimp2Op::Terfc, _) if self.omega.is_some() => Err(
                "[mp2] omega is not read by att-rimp2 with att_operator = \"terfc\" (its \
                 sharpness is derived from att_r0, or set decoupled by att_omega); remove omega"
                    .to_string(),
            ),
            (AttRimp2Op::Terfc, Some(r0)) if !(r0.is_finite() && r0 > 0.0) => {
                Err(format!("[mp2] att_r0 must be finite and > 0 (Å), got {r0}"))
            }
            _ => Ok(()),
        }
    }

    /// The correlation `Operator` an `att-rimp2` run attenuates with, built
    /// from the strictly validated `att_operator` / `omega` / `att_r0` /
    /// `att_omega` keys ([`Mp2Cfg::att_rimp2_op`] has already refused the
    /// combinations that would be silently ignored). Å and Å⁻¹ at the TOML
    /// boundary, Bohr in the operator. The SCF operator is NOT this one.
    ///
    /// With `att_operator = "terfc"` and no `att_r0`, `r0` is the basis-aware
    /// default of [`ferric_mp2::terfc_r0`] for `basis`; an untabulated basis
    /// is an error.
    pub fn att_rimp2_operator(
        &self,
        basis: &str,
    ) -> Result<ferric_integrals::operator::Operator, String> {
        use ferric_integrals::operator::Operator;
        let ang_to_bohr = ferric_core::units::ANGSTROM_TO_BOHR;
        // Å⁻¹ -> Bohr⁻¹ multiplies by BOHR_TO_ANGSTROM (Å per Bohr).
        let inv_ang_to_inv_bohr = ferric_core::units::BOHR_TO_ANGSTROM;
        Ok(match self.att_rimp2_op()? {
            AttRimp2Op::Erfc => Operator::erfc(self.omega_per_angstrom() * inv_ang_to_inv_bohr),
            AttRimp2Op::Terfc => {
                let r0 = self.att_terfc_r0(basis)?.r0_angstrom * ang_to_bohr;
                match self.att_omega {
                    None => Operator::terfc(r0),
                    Some(w) => Operator::terfc_with_omega(r0, w * inv_ang_to_inv_bohr),
                }
            }
        })
    }

    /// The terfc `r0` for `basis`: `[mp2] att_r0` when set, else the table
    /// default (`note` carries the line to print), else an error.
    pub fn att_terfc_r0(
        &self,
        basis: &str,
    ) -> Result<ferric_mp2::terfc_r0::ResolvedTerfcR0, String> {
        ferric_mp2::terfc_r0::resolve_terfc_r0(basis, self.att_r0)
            .map_err(|e| format!("[mp2] att_r0: {e}"))
    }

    /// True when any `oo_*` orbital-optimization key is set.
    pub fn sets_oo_keys(&self) -> bool {
        self.oo_max_iter.is_some()
            || self.oo_grad_conv.is_some()
            || self.oo_level_shift.is_some()
            || self.oo_diis_size.is_some()
    }

    /// Range checks on the `oo_*` keys (the kind check is
    /// [`Config::validate_cli_wired_keys`]'s).
    fn validate_oo_keys(&self) -> Result<(), String> {
        if self.oo_max_iter == Some(0) {
            return Err("[mp2] oo_max_iter must be >= 1".to_string());
        }
        if self.oo_diis_size == Some(0) {
            return Err("[mp2] oo_diis_size must be >= 1".to_string());
        }
        if let Some(g) = self.oo_grad_conv {
            if !(g.is_finite() && g > 0.0) {
                return Err(format!(
                    "[mp2] oo_grad_conv must be finite and > 0, got {g}"
                ));
            }
        }
        if let Some(ls) = self.oo_level_shift {
            if !(ls.is_finite() && ls >= 0.0) {
                return Err(format!(
                    "[mp2] oo_level_shift must be finite and >= 0 (Hartree), got {ls}"
                ));
            }
        }
        Ok(())
    }

    /// `[mp2] linlccd_variant` for `kind = "linlccd"`, parsed strictly by the
    /// shared [`ferric_cc::linlccd::LadderVariant::parse_config_str`]:
    /// `"hh"` (default), `"drivers-only"`, `"full"`. Anything else is an
    /// error listing the valid spellings, never a silent default.
    pub fn linlccd_variant(&self) -> Result<ferric_cc::linlccd::LadderVariant, String> {
        match self.linlccd_variant.as_deref() {
            None => Ok(ferric_cc::linlccd::LadderVariant::Hh),
            Some(s) => ferric_cc::linlccd::LadderVariant::parse_config_str(s)
                .map_err(|e| format!("[mp2] linlccd_variant: {e}")),
        }
    }

    /// `[mp2] linlccd_integrals` for `kind = "linlccd"`, parsed strictly by
    /// the shared [`ferric_cc::linlccd::LinLccdIntegrals::parse_config_str`]:
    /// `"ri"` (default) or `"exact"`.
    pub fn linlccd_integrals(&self) -> Result<ferric_cc::linlccd::LinLccdIntegrals, String> {
        match self.linlccd_integrals.as_deref() {
            None => Ok(ferric_cc::linlccd::LinLccdIntegrals::Ri),
            Some(s) => ferric_cc::linlccd::LinLccdIntegrals::parse_config_str(s)
                .map_err(|e| format!("[mp2] linlccd_integrals: {e}")),
        }
    }

    /// The `[mp2]` keys this file SET, read from serde's own view of the
    /// struct (a key is set when it serializes at all: `toml` skips `None`
    /// fields and, unlike `serde_json`, keeps a non-finite float such as
    /// `nan`/`inf` instead of mapping it to null). `frozen_core` is never
    /// listed: every correlated kind reads it.
    pub fn set_keys(&self) -> Vec<String> {
        section_keys_set(self)
    }

    /// Build the MP2-V (`method.kind = "mp2-v"`) library config from the
    /// `mp2v_*` keys, starting from the published MP2-V(terfc, aTZ)
    /// parameterization and overriding only what the TOML actually set.
    ///
    /// Every string knob parses strictly (unknown values are a hard error, per
    /// the config-honesty convention). `r0` is Å at the CLI boundary and
    /// converted to Bohr here, the same way `r0_bonded`/`r0_nonbonded` are —
    /// and when it is set, the VV10 damping's r₀ is moved with it via
    /// `from_r0_angstrom`, so the two halves of Eq. 11 cannot silently diverge.
    ///
    /// `frozen_core` and `memory_budget_bytes` come from the shared `[mp2]
    /// frozen_core` key and `[memory]`, matching every other MP2-family method.
    /// `mol` is needed only to resolve a `frozen_core = "auto"` against this
    /// molecule (see `FrozenCore::resolve`).
    pub fn build_att_vv10_config(
        &self,
        mol: &Molecule,
        budget_bytes: Option<usize>,
    ) -> Result<ferric_mp2::att_vv10::AttVv10Config, String> {
        let mut cfg = self.att_vv10_parameters()?;
        cfg.frozen_core = self.frozen_core.resolve(mol);
        cfg.memory_budget_bytes = budget_bytes;
        Ok(cfg)
    }

    /// The `mp2v_*` keys of [`Self::build_att_vv10_config`].
    pub fn att_vv10_parameters(&self) -> Result<ferric_mp2::att_vv10::AttVv10Config, String> {
        use ferric_dft::grid::AtomicGridConfig;
        use ferric_dft::vv10::Vv10Damping;
        use ferric_mp2::att_vv10::{AttVv10Attenuator, AttVv10Config};

        // Start from the published parameterization: r0 = 1.00 A, b = 11.0,
        // C = 0.0089, terfc attenuator, terfc-damped VV10.
        let mut cfg = AttVv10Config::mp2_v_terfc_atz();

        cfg.attenuator = match self
            .mp2v_attenuator
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
        {
            None => cfg.attenuator,
            Some(ref s) if s == "terfc" => AttVv10Attenuator::Terfc,
            Some(ref s) if s == "erfc" => AttVv10Attenuator::Erfc,
            Some(other) => {
                return Err(format!(
                    "[mp2] mp2v_attenuator: unknown value \"{other}\"; expected \"terfc\" (published) or \"erfc\" (control)"
                ))
            }
        };

        // Set the damping BEFORE r0, so `from_r0_angstrom` (which only syncs a
        // Terfc damping) sees the final variant.
        cfg.vv10_damping = match self
            .mp2v_vv10_damping
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
        {
            None => cfg.vv10_damping,
            Some(ref s) if s == "terfc" => Vv10Damping::Terfc {
                r0_bohr: cfg.r0_bohr,
                // The seam sharpness is derived from `cfg.omega` at evaluation
                // time (`effective_vv10_damping`), so `mp2v_omega` need not —
                // and must not — be duplicated here.
                omega_bohr_inv: None,
            },
            Some(ref s) if s == "none" => Vv10Damping::None,
            Some(other) => {
                return Err(format!(
                    "[mp2] mp2v_vv10_damping: unknown value \"{other}\"; expected \"terfc\" (published, Eq. 11) or \"none\" (bare VV10, double-counts short range)"
                ))
            }
        };

        if let Some(r0_ang) = self.mp2v_r0 {
            // `is_finite()` already rejects NaN/inf, so a plain `<= 0.0`
            // suffices here and reads better than the negated comparison.
            if !r0_ang.is_finite() || r0_ang <= 0.0 {
                return Err(format!(
                    "[mp2] mp2v_r0 must be finite and > 0 (got {r0_ang} A)"
                ));
            }
            // Keeps the VV10 damping r0 in lockstep with the MP2 r0.
            cfg = cfg.from_r0_angstrom(r0_ang);
        }
        if let Some(b) = self.mp2v_b {
            if !b.is_finite() {
                return Err(format!("[mp2] mp2v_b must be finite (got {b})"));
            }
            cfg.vv10.b = b;
        }
        if let Some(c) = self.mp2v_c {
            if !c.is_finite() {
                return Err(format!("[mp2] mp2v_c must be finite (got {c})"));
            }
            cfg.vv10.c = c;
        }

        if let Some(w_ang) = self.mp2v_omega {
            if !w_ang.is_finite() || w_ang <= 0.0 {
                return Err(format!(
                    "[mp2] mp2v_omega must be finite and > 0 (got {w_ang} A^-1); omit it for \
                     the curvature-linked width 1/(r0*sqrt(2))"
                ));
            }
            if cfg.attenuator == AttVv10Attenuator::Erfc {
                return Err(
                    "[mp2] mp2v_omega applies to the terfc attenuator only; the erfc \
                     control's width is 1/(r0*sqrt(2)) by definition. Drop mp2v_omega or set \
                     mp2v_attenuator = \"terfc\"."
                        .to_string(),
                );
            }
            // Å⁻¹ at the TOML boundary (like `omega`/`terf_omega` elsewhere),
            // Bohr⁻¹ internally.
            cfg.omega = Some(w_ang * ferric_core::units::BOHR_INV_PER_ANG_INV);
        }

        let n_radial = self.mp2v_nlc_n_radial.unwrap_or(cfg.nlc_grid.n_radial);
        let n_angular = self.mp2v_nlc_n_angular.unwrap_or(cfg.nlc_grid.n_angular);
        if n_radial == 0 || n_angular == 0 {
            return Err(format!(
                "[mp2] mp2v_nlc_n_radial/mp2v_nlc_n_angular must be > 0 (got {n_radial}x{n_angular})"
            ));
        }
        cfg.nlc_grid = AtomicGridConfig {
            n_radial,
            n_angular,
            // Deliberately unpruned: `PruneScheme::NwchemLike` hard-errors at
            // n_angular = 50, which is this grid's default.
            prune: None,
            weight_cut: None,
            partition: ferric_dft::becke::PartitionScheme::Becke,
        };
        Ok(cfg)
    }
}

/// The keys of a section that serialize at all, so the ones its file set
/// (see [`Mp2Cfg::set_keys`]).
fn section_keys_set<T: Serialize>(section: &T) -> Vec<String> {
    match toml::Value::try_from(section) {
        Ok(toml::Value::Table(m)) => m.into_iter().map(|(k, _)| k).collect(),
        _ => Vec::new(),
    }
}

#[derive(Deserialize, Serialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct RpaCfg {
    pub auxbasis: Option<String>,
    /// Core orbitals excluded from the RPA correlation treatment: an explicit
    /// count, or `"auto"` for the standard small-core count of this molecule.
    /// Default 0 (all-electron). See [`FrozenCore`].
    #[serde(default, skip_serializing)]
    pub frozen_core: FrozenCore,
    /// Number of imaginary-frequency quadrature points.
    ///
    /// Unset: `ferric_rpa::config::DEFAULT_RPA_QUAD_POINTS` (20) for every RPA
    /// correlation energy and gradient, `ferric_gw::DEFAULT_N_QUAD` (48) for
    /// `gw` and `bse-tda`.
    pub n_quad: Option<usize>,
    /// Imaginary-frequency quadrature scheme. One of:
    ///   "elliptic"                        — midpoint rule on the reference's excitation energies, with a
    ///                                       printed error estimate (default of the RPA energies and gradients)
    ///   "gauss-legendre" | "gl"           — GL nodes mapped via ω = u₀(1+x)/(1−x) (default of gw and bse-tda)
    ///   "minimax" | "mm"                  — not a minimax rule: "gauss-legendre" with u₀ from a table in n_quad
    ///   "chebyshev-tan" | "chebyshev" | "ct" — Eshuis-Yarkony-Furche Chebyshev-2 nodes, ω = u₀ tan(π(1+x)/4)
    ///
    /// Unknown values are a hard error, and so is "elliptic" for `gw` and
    /// `bse-tda`. `u0` is honoured by "gauss-legendre" and "chebyshev-tan";
    /// "minimax" and "elliptic" set their own scale and ignore it with a
    /// warning. `u0` without `quadrature` selects "gauss-legendre".
    pub quadrature: Option<String>,
    /// Drop dielectric modes with |λ − 1| at or below this. Unset is 0: every
    /// mode is kept, for energies, gradients and GW alike.
    pub trunc_thresh: Option<f64>,
    /// Nuclear gradient of `task = "optimize"`: `"analytic"` (Z-vector relaxed
    /// densities; full-rank, dense chi0, Coulomb only) or `"fd"` (3-point
    /// central finite difference, h = 5e-4 Bohr, `6 N_atoms` RHF + RPA
    /// energies). Unset: analytic when the configuration allows it, else finite differences with the reason
    /// printed and recorded in the certificate. An explicit `"analytic"` with
    /// a truncating `trunc_thresh` or a sparse `chi0_sparsity` is an error.
    /// Unknown values are a hard error.
    pub gradient: Option<String>,
    /// No effect, and a warning when set: the static dielectric matrix is
    /// diagonalized by one dense eigh, which has no threshold. Accepted, with
    /// its older name `davidson_conv_thresh`, so that existing inputs run.
    #[serde(alias = "davidson_conv_thresh")]
    pub eigensolver_conv_thresh: Option<f64>,
    /// χ₀ sparsity strategy. One of:
    ///   "dense"            — dense MO-basis χ₀ (default, exact)
    ///   "boys"             — Boys-screened, default thresh 1e-4
    ///   `"boys:<thresh>"`    — Boys-screened with explicit threshold, e.g. "boys:1e-3"
    ///
    /// Only the name selects the screening; the molecule's size never does.
    /// `"auto"` (which used to switch at 30 atoms) still parses, runs the dense
    /// χ₀ and warns.
    pub chi0_sparsity: Option<String>,
    /// Scale (Eₕ) of the "gauss-legendre" and "chebyshev-tan" maps. Unset:
    /// 1.5 for the default grid of `gw` and `bse-tda`, else 0.5.
    pub u0: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub run_diagnostics: bool,
    /// If set, write PDEP eigenpotentials to `<prefix>_eigpot_NNN.cube`: each
    /// cube holds the charge density Σ_P c_P χ_P(r) whose Coulomb potential is
    /// the eigenpotential (unit Coulomb self-energy).
    pub export_eigpot_prefix: Option<String>,
    /// Number of leading eigenpotentials to export (default: 10).
    pub export_eigpot_count: Option<usize>,
    /// Cube grid spacing in Bohr (default: 0.2).
    pub cube_spacing: Option<f64>,
    /// Cube grid margin in Bohr beyond bounding box (default: 4.0).
    pub cube_margin: Option<f64>,
    /// If set, write per-molecule features to this NPZ path (eigenpotentials,
    /// coords, atomic numbers, optional ESP-at-atoms and α tensor).
    pub export_npz: Option<String>,
    /// Compute and include ESP at each nuclear position in the NPZ bundle.
    /// Default: true when `export_npz` is set.
    pub compute_esp: Option<bool>,
    /// Sample the electrostatic potential on the van der Waals surface, not at
    /// the nuclei. `esp_atoms` is dominated by each atom's own nuclear cusp and
    /// separates elements perfectly (H, C, N, O, F occupy disjoint ranges), so
    /// it leaks identity to any model asked to predict it. The surface field is
    /// what a binding partner feels and what shape/electrostatics-conditioned
    /// generative models consume.
    pub compute_esp_surface: Option<bool>,
    /// vdW-radius multiplier for the `compute_esp_surface` shell (default 1.4).
    pub esp_surface_vdw_scale: Option<f64>,
    /// Lebedev order per atom for the `compute_esp_surface` shell (default 110).
    pub esp_surface_n_angular: Option<usize>,
    /// Compute and include the static polarizability tensor in the NPZ bundle
    /// (`alpha_tensor`). Together with `compute_alpha_atomic` it also emits
    /// `alpha_ct` (see there). Default: true when `export_npz` is set.
    pub compute_polarizability: Option<bool>,
    /// Compute and include the per-atom **Becke** intrinsic polarizability
    /// (`alpha_atomic`, shape (N, 3, 3)): the Krishtal–Senet–Van Alsenoy
    /// definition (JCP 125, 034312 (2006)), atom-centred dipole w_A (r − R_A)
    /// on the bra and the molecular dipole on the field-side ket. Charge
    /// transfer between atoms is excluded, so Σ_A alpha_atomic ≠ alpha_tensor;
    /// when `compute_polarizability` is also on, the remainder
    /// `alpha_ct = alpha_tensor − Σ_A alpha_atomic` (3, 3) is exported too.
    ///
    /// This path always uses the Becke partition (`pdep_polarizability_becke`);
    /// it is NOT governed by `c6_partition`, which only selects the partition
    /// for the C6 lane. Per-atom magnitudes are strongly partition-dependent
    /// (~10× between schemes) — see the `per-atom-c6-status` finding — so do
    /// not compare these against Hirshfeld-partitioned per-atom α.
    /// Default: true when `export_npz` is set.
    pub compute_alpha_atomic: Option<bool>,
    /// Compute and include the electric field at each nuclear position in the
    /// NPZ bundle (stored as `electric_field`, shape (natoms, 3), a.u.).
    /// Default: true when `export_npz` is set.
    pub compute_electric_field: Option<bool>,
    /// Include the AO-basis density matrix in the NPZ bundle (stored as
    /// `density_matrix`, shape (n_bf, n_bf), float64). Needed downstream for
    /// CM5 charge derivation and density-derived properties.
    /// Default: true when `export_npz` is set.
    pub compute_density_matrix: Option<bool>,
    /// Compute and include the molecular dipole moment in the NPZ bundle
    /// (stored as `dipole`, shape (3,), float64, atomic units e·a0). This is the
    /// exact dipole of the SCF/RPA total density, μ = −Tr(P·D) + Σ_A Z_A R_A,
    /// where D is the AO dipole-integral matrix ⟨μ|r|ν⟩ about the origin. Neutral
    /// molecules → origin-independent. It is the QC ground-truth dipole against
    /// which partition-derived (Löwdin/Hirshfeld) dipoles are adjudicated.
    /// Default: true when `export_npz` is set.
    pub compute_dipole: Option<bool>,
    /// Compute and include Hirshfeld atomic charges in the NPZ bundle
    /// (stored as `hirshfeld_charges`, shape (natoms,), float64, units of e).
    /// These are the Hirshfeld baseline charges; downstream CM5 pair-correction
    /// is applied in the consumer.
    /// Default: true when `export_npz` is set.
    pub compute_hirshfeld_charges: Option<bool>,
    /// Compute and include Löwdin atomic charges (from symmetrically-
    /// orthogonalized AOs) in the NPZ bundle as `lowdin_charges`,
    /// shape (natoms,), float64, e. Recommended baseline charges for CM5
    /// (no proatom approximation, basis-set-stable).
    /// Default: true when `export_npz` is set.
    pub compute_lowdin_charges: Option<bool>,
    /// Compute and include Mulliken atomic charges (the standard textbook
    /// population analysis, D@S diagonal) in the NPZ bundle as
    /// `mulliken_charges`, shape (natoms,), float64, e. More basis-set-
    /// sensitive than Löwdin — included as the standard baseline every QC
    /// package provides, not a recommended charge scheme.
    /// Default: true when `export_npz` is set.
    pub compute_mulliken_charges: Option<bool>,
    /// Compute and include CHELPG atomic charges (units of e) in the NPZ
    /// bundle as `chelpg_charges`, shape (natoms,), float64. Structurally
    /// different from Hirshfeld/Löwdin/Mulliken: an ESP-FITTED scheme (atom-
    /// centered point charges chosen to best reproduce the molecular
    /// electrostatic potential on a grid around the molecule), not a
    /// population partition. Standard scheme for force-field electrostatics.
    /// Default: true when `export_npz` is set.
    pub compute_chelpg_charges: Option<bool>,
    /// Compute and include RESP atomic charges (units of e) in the NPZ
    /// bundle as `resp_charges`, shape (natoms,), float64. Same ESP grid-fit
    /// as CHELPG plus a hyperbolic restraint damping non-hydrogen charges
    /// toward zero (single-stage restrained fit — not full multi-stage/
    /// multi-conformer RESP averaging). Default: true when `export_npz` is set.
    pub compute_resp_charges: Option<bool>,
    /// Compute per-atom anisotropic C6 dispersion coefficients and include them
    /// in the NPZ bundle (`c6_iso`, `c6_aniso`, `alpha_atomic_dynamic`,
    /// `c6_freqs`, `c6_weights`, `c6_molecular_iso`, `c6_partition`,
    /// `c6_source`, and — for `c6_source = "pdep"` only — the dynamic
    /// charge-transfer remainder `alpha_ct_dynamic` (nfreq, 3, 3) =
    /// molecular α(iω) − Σ_A α^A(iω)). Default: true when `export_npz` is set.
    pub compute_c6: Option<bool>,
    /// Accept an NPZ bundle that is MISSING one or more requested properties,
    /// and still exit 0. Default: false (an incomplete bundle fails the run).
    ///
    /// # Why the default is false
    ///
    /// Each property in the export path is computed in a
    /// `match { Ok => Some, Err => { warn; None } }` arm, and the bundle is
    /// written regardless with the gaps as absent arrays. With no non-zero exit
    /// anywhere in that block, a run whose polarizability step was refused by
    /// the memory gate produced a well-formed, feature-poor NPZ and reported
    /// success — indistinguishable to a caller from a complete one except by
    /// re-reading stderr.
    ///
    /// That is how a 500-molecule QM9 feature regeneration lost `alpha_atomic`
    /// on 476 of 500 molecules without a single failing job.
    ///
    /// The per-property warnings remain: a partial bundle is sometimes what a
    /// user wants, and forcing a re-run of an expensive SCF to recover the
    /// properties that DID work would be worse. What the default changes is
    /// only that the run stops claiming success. Set this to `true` to opt back
    /// in when gaps are acceptable — the honest form of what used to be
    /// implicit. It forgives gaps in a bundle that was written; a bundle that
    /// could not be written at all still fails the run.
    pub allow_partial_npz: Option<bool>,
    /// C6 polarizability source. One of:
    ///   "ts"   — Tkatchenko-Scheffler single-pole model (default)
    ///   "pdep" — true PDEP-RPA dynamic α(iω) on the RPA quadrature grid
    ///   "mbd"  — many-body dispersion (coupled-dipole) on top of the TS α.
    ///            Post-G8 (live free-atom SCF, no hardcoded vol_free table),
    ///            MBD screening modestly improves TS's worst case (SiH4 at
    ///            aug-cc-pVTZ: TS +28.7% vs DOSD, MBD +24.3%) rather than
    ///            making it worse. Residual
    ///            error remains real: screening a still-imperfect free-atom
    ///            reference for soft covalent atoms can't fully repair it.
    ///
    /// Unknown values are a hard error (they used to silently run "ts").
    pub c6_source: Option<String>,
    /// Per-atom partition for C6: "hirshfeld" or "becke". Unset defaults to
    /// Hirshfeld when `c6_source = "pdep"`, Becke for "ts"/"mbd".
    /// Hirshfeld is required for correct anisotropy in pdep C6 — Becke atom-centred
    /// dipoles lose charge-transfer contributions and invert bond-axis ordering.
    /// For TS, partition only affects alpha_static shape; Hirshfeld volumes are
    /// always used for the volume ratio regardless of this setting.
    ///
    /// Unknown values are a hard error (they used to silently use the default).
    pub c6_partition: Option<String>,
    /// XC functional for the RPA *reference* orbitals (e.g. "PBE0", "PBE").
    /// `None` (default) uses a Hartree-Fock reference (RPA@HF). Setting this
    /// runs the closed-shell KS-DFT solver first, so the RPA/PDEP response and
    /// C6 are built on KS orbitals (RPA@PBE0 etc.) — KS orbitals have smaller
    /// HOMO-LUMO gaps, raising the polarizability toward experiment.
    pub xc: Option<String>,
}

impl RpaCfg {
    /// The `[rpa]` keys this file set (a `frozen_core` of 0 and
    /// `run_diagnostics = false`, their defaults, are not listed).
    pub fn set_keys(&self) -> Vec<String> {
        let mut keys = section_keys_set(self);
        if self.frozen_core != FrozenCore::default() {
            keys.push("frozen_core".to_string());
        }
        keys
    }

    /// The frequency quadrature of an RPA correlation energy or gradient.
    pub fn rpa_quadrature(&self) -> Result<ferric_rpa::config::QuadratureConfig, String> {
        use ferric_rpa::config::QuadratureConfig;
        QuadratureConfig::from_keys(
            self.quadrature.as_deref(),
            self.n_quad,
            self.u0,
            QuadratureConfig::elliptic_default(),
        )
        .map_err(|e| format!("[rpa] {e}"))
    }

    /// The W grid of `gw` and `bse-tda`.
    pub fn gw_quadrature(&self) -> Result<ferric_rpa::config::QuadratureConfig, String> {
        ferric_gw::quadrature_from_keys(self.quadrature.as_deref(), self.n_quad, self.u0)
            .map_err(|e| format!("[rpa] {e}"))
    }

    /// The PDEP-RPA configuration of the `[rpa]` keys on `quadrature`
    /// ([`Self::rpa_quadrature`] or [`Self::gw_quadrature`]): the library's
    /// defaults with every key that was set applied.
    pub fn pdep_config(
        &self,
        quadrature: ferric_rpa::config::QuadratureConfig,
        frozen_core: usize,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_rpa::PdepRpaConfig, String> {
        self.warn_unused_conv_thresh();
        let d = ferric_rpa::PdepRpaConfig::default();
        Ok(ferric_rpa::PdepRpaConfig {
            frozen_core,
            trunc_thresh: self.trunc_thresh.unwrap_or(d.trunc_thresh),
            quadrature,
            run_diagnostics: self.run_diagnostics,
            chi0_sparsity: self.parse_chi0_sparsity()?,
            memory_budget_bytes,
            ..d
        })
    }

    /// The dRPA configuration of every rs-mp2-rpa route: the library's
    /// defaults with the `[rpa]` keys that kind reads applied.
    pub fn rs_mp2_rpa_drpa(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_rpa::PdepRpaConfig, String> {
        let d = ferric_rpa::RsMp2RpaConfig::default().drpa;
        Ok(ferric_rpa::PdepRpaConfig {
            trunc_thresh: self.trunc_thresh.unwrap_or(d.trunc_thresh),
            quadrature: self.rpa_quadrature()?,
            memory_budget_bytes,
            ..d
        })
    }

    /// `[rpa] allow_partial_npz`, off by default.
    pub fn allows_partial_npz(&self) -> bool {
        self.allow_partial_npz.unwrap_or(false)
    }

    /// `[rpa] gradient` through the strict shared parser; `None` when unset
    /// (the default then resolves by `RpaGradientMethod::resolve_default`).
    pub fn requested_gradient(
        &self,
    ) -> Result<Option<ferric_rpa::gradient::RpaGradientMethod>, String> {
        use ferric_rpa::gradient::RpaGradientMethod;
        self.gradient
            .as_deref()
            .map(|s| RpaGradientMethod::parse_config_str(s).map_err(|e| e.to_string()))
            .transpose()
    }

    /// `[rpa] chi0_sparsity` through `Chi0Sparsity::parse_config_str`, which
    /// lists the accepted forms.
    pub fn parse_chi0_sparsity(&self) -> Result<ferric_rpa::config::Chi0Sparsity, String> {
        // Canonical parser lives on the type (shared with the Python bindings).
        ferric_rpa::config::Chi0Sparsity::parse_config_str(self.chi0_sparsity.as_deref())
    }

    /// Warns when `[rpa] eigensolver_conv_thresh` is set: no PDEP eigensolver
    /// iterates, so nothing reads it.
    pub fn warn_unused_conv_thresh(&self) {
        if self.eigensolver_conv_thresh.is_some() {
            eprintln!(
                "warning: [rpa] eigensolver_conv_thresh is ignored: the static dielectric \
                 matrix is diagonalized by one dense eigh, which has no convergence \
                 threshold; remove the key"
            );
        }
    }
}

/// The `[gw]` TOML section: `GwConfig` knobs for `method.kind = "gw"`. Reuses
/// the existing `[rpa]` section for the underlying `PdepRpaConfig` (a GW run
/// needs both — `[rpa]` for the screened-interaction PDEP basis, `[gw]` for
/// the self-energy/QP-solver knobs), exactly like `pdep-rpa` already does.
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct GwCfg {
    /// GW method: "g0w0" | "cohsex" | "evgw0" | "evgw" (case-insensitive).
    /// Unknown values are a hard error — never silently defaults to G0W0.
    pub method: Option<String>,
    /// Range of MOs (absolute indices, `[lo, hi)`) for which to compute QP
    /// energies. Unset → library default `{HOMO-2..LUMO+2}`.
    pub qp_mos: Option<[usize; 2]>,
    /// Max evGW/evGW0 outer (eigenvalue self-consistency) iterations.
    pub max_ev_iter: Option<usize>,
    /// evGW/evGW0 convergence threshold on |Δε^QP|_max (Ha).
    pub ev_conv_thresh: Option<f64>,
    /// Number of Padé continued-fraction nodes, picked from a fixed
    /// 100-point imaginary-axis grid that does not depend on `[rpa] n_quad`.
    /// 0/unset → 18 nodes (the PySCF `gw_ac` default).
    pub pade_npts: Option<usize>,
    /// Newton-step damping for the QP solver.
    pub qp_newton_damp: Option<f64>,
    /// Real-axis continuation of Σ_c: `"contour"` (unset: contour
    /// deformation with the real-frequency W for every state), `"hybrid"`
    /// (Thiele–Padé within 0.6 Ha of ε_F unless its amplification exceeds
    /// 1e6, contour deformation otherwise) or `"pade"` (Thiele–Padé for
    /// every state). Unknown values are a hard error.
    pub qp_continuation: Option<String>,
    /// Cap on real-frequency W evaluations per QP state under
    /// a state solved by contour deformation. Unset → 20000.
    pub contour_max_w_evals: Option<usize>,
    /// Frozen core for the GW self-energy build: an explicit count, or
    /// `"auto"` for the standard small-core count of this molecule (see
    /// [`FrozenCore`]). Must match `[rpa] frozen_core` for self-consistency
    /// between W and Σ — the CLI passes this value to both
    /// `GwConfig.frozen_core` and overrides the PDEP config's frozen_core
    /// with it. Unset (not `"none"`) falls back to `[rpa] frozen_core`, which
    /// is why this one key is an `Option` while the others are not.
    pub frozen_core: Option<FrozenCore>,
    /// Scissor shift (Hartree) added to every virtual orbital energy before
    /// assembling the RPAx@KS diagonal. Only consumed by
    /// `method.kind = "tdhf-static-polarizability"`
    /// (`ferric_gw::bse::run_rpax_static_polarizability`'s `scissor` arg) — a
    /// cheap proxy for widening a KS gap toward a GW-level gap. Unset → 0.0
    /// (plain KS). Ignored by the other `[gw]`-consuming method kinds.
    ///
    /// NOTE: the 0.0 default is the setting that triggers the known excitonic
    /// instability (a negative α diagonal) on several small closed-shell
    /// molecules. That is now REFUSED in the library rather than returned, so a
    /// `scissor = 0.0` run on an affected system aborts with an actionable
    /// error naming ~0.3–0.4 Ha as the remedy — see
    /// `ferric_gw::bse::check_alpha_diagonal_positive`. The default is left at
    /// 0.0 deliberately: silently substituting a nonzero scissor would change
    /// the physics behind the user's back.
    pub scissor: Option<f64>,
    /// Open-shell reference for `method.kind = "gw"`: `"uhf"` (default) or
    /// `"rohf"` (case-insensitive; anything else is an error). With `[rpa] xc`
    /// the reference becomes UKS or ROKS respectively. Same values as the
    /// Python `run_u_gw(reference=)` kwarg. Only meaningful for an open-shell
    /// molecule (multiplicity > 1): a closed-shell `gw` runs on an RHF/RKS
    /// reference, so setting it there is an error rather than a silent no-op.
    pub reference: Option<String>,
}

/// `[gw] reference` and `[mp2] reference`, strictly parsed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpenShellReference {
    /// `solve_uhf` (UKS with `[rpa] xc`).
    Uhf,
    /// `solve_rohf` (ROKS with `[rpa] xc`).
    Rohf,
}

impl OpenShellReference {
    /// The value of `key` (`"uhf"` or `"rohf"`, any case); unset is UHF.
    fn parse(key: &str, value: Option<&str>) -> Result<Self, String> {
        match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("uhf") => Ok(Self::Uhf),
            Some("rohf") => Ok(Self::Rohf),
            Some(other) => Err(format!(
                "{key}: unknown value \"{other}\"; expected \"uhf\" or \"rohf\""
            )),
        }
    }
}

impl Mp2Cfg {
    /// Parse `[mp2] reference`; unset is UHF.
    pub fn parse_reference(&self) -> Result<OpenShellReference, String> {
        OpenShellReference::parse("[mp2] reference", self.reference.as_deref())
    }
}

impl GwCfg {
    /// `[gw] scissor` (Ha), 0 by default.
    pub fn scissor_shift(&self) -> f64 {
        self.scissor.unwrap_or(0.0)
    }

    /// The `[gw]` quasiparticle-solver keys, unset ones at their defaults.
    /// The caller sets `frozen_core`, the memory budget and `verbose`.
    pub fn solver_config(&self) -> Result<ferric_gw::GwConfig, String> {
        let (qp_continuation, contour_max_w_evals) = self.parse_continuation()?;
        let d = ferric_gw::GwConfig::default();
        Ok(ferric_gw::GwConfig {
            method: self.parse_method()?,
            qp_mos: self.qp_mos.map(|[lo, hi]| lo..hi),
            max_ev_iter: self.max_ev_iter.unwrap_or(d.max_ev_iter),
            ev_conv_thresh: self.ev_conv_thresh.unwrap_or(d.ev_conv_thresh),
            pade_npts: self.pade_npts.unwrap_or(d.pade_npts),
            qp_newton_damp: self.qp_newton_damp.unwrap_or(d.qp_newton_damp),
            qp_continuation,
            contour_max_w_evals,
            ..d
        })
    }

    /// Parse `[gw] reference`; unset is UHF.
    pub fn parse_reference(&self) -> Result<OpenShellReference, String> {
        OpenShellReference::parse("[gw] reference", self.reference.as_deref())
    }

    /// Parse the `[gw] method` TOML string into a [`ferric_gw::GwMethod`].
    /// Unset defaults to G0W0 (matches `GwConfig::default()`); unknown
    /// strings are a hard error (this repo's strict-config-parsing
    /// convention — never silently default to a method the user didn't ask
    /// for).
    pub fn parse_method(&self) -> Result<ferric_gw::GwMethod, String> {
        use ferric_gw::GwMethod;
        match self.method.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            None => Ok(GwMethod::G0W0),
            Some(ref s) if s == "g0w0" => Ok(GwMethod::G0W0),
            Some(ref s) if s == "cohsex" => Ok(GwMethod::Cohsex),
            Some(ref s) if s == "evgw0" => Ok(GwMethod::EvGw0),
            Some(ref s) if s == "evgw" => Ok(GwMethod::EvGw),
            Some(other) => Err(format!(
                "[gw] method: unknown value \"{other}\"; expected \"g0w0\", \"cohsex\", \"evgw0\", or \"evgw\""
            )),
        }
    }

    /// `qp_continuation` and `contour_max_w_evals` resolved: unset gives the
    /// contour default and [`ferric_gw::DEFAULT_CONTOUR_MAX_W_EVALS`]; an
    /// unknown continuation or a zero cap is an error.
    pub fn parse_continuation(&self) -> Result<(ferric_gw::QpContinuation, usize), String> {
        let cont = self
            .qp_continuation
            .as_deref()
            .map(ferric_gw::QpContinuation::parse)
            .transpose()
            .map_err(|e| format!("[gw] {e}"))?
            .unwrap_or_default();
        let cap = match self.contour_max_w_evals {
            Some(0) => return Err("[gw] contour_max_w_evals must be positive".to_string()),
            Some(n) => n,
            None => ferric_gw::DEFAULT_CONTOUR_MAX_W_EVALS,
        };
        Ok((cont, cap))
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

fn default_n_roots() -> usize {
    ferric_tddft::tddft::TddftConfig::default().n_roots
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct TddftCfg {
    #[serde(default = "default_n_roots")]
    pub n_roots: usize,
    /// Reference functional (the SCF runs with it). Selects the exact
    /// exchange (a global fraction, or c_sr / c_lr / ω for a range-separated
    /// hybrid) and the f_xc kernel; VV10 functionals and meta-GGAs without a
    /// kernel are refused. Absent = HF reference (CIS / TDHF).
    pub xc: Option<String>,
    /// Override of the exact-exchange fraction on the `−c_HF` terms. Only
    /// accepted together with `xc` (an HF reference with `c_hf != 1` is
    /// refused); the f_xc kernel still comes from `xc`.
    pub c_hf: Option<f64>,
    /// Eigensolver: `"dense"`, `"davidson"` or `"auto"` (default). Parsed
    /// strictly by [`TddftCfg::solver`].
    pub solver: Option<String>,
    /// Spin of the excited states: `"singlet"` (default) or `"triplet"`.
    /// Parsed strictly by [`TddftCfg::spin`].
    pub spin: Option<String>,
    /// With `[pcm]`: `"nonequilibrium"` (default; the response term at
    /// `[pcm] eps_optical`) or `"equilibrium"` (at the static dielectric).
    pub pcm_solvation: Option<String>,
}

impl Config {
    /// The TDDFT response's PCM model from `[pcm]` (ground-state `pcm`,
    /// `solvent`, `eps_optical`) and `[tddft] pcm_solvation`: the rules of
    /// [`ferric_tddft::TddftPcm::from_settings`], shared with Python.
    pub fn tddft_pcm(&self, pcm: ferric_pcm::PcmConfig) -> Result<ferric_tddft::TddftPcm, String> {
        let p = self.pcm.as_ref();
        ferric_tddft::TddftPcm::from_settings(
            pcm,
            p.and_then(|p| p.solvent.as_deref()),
            p.and_then(|p| p.eps_optical),
            self.tddft.pcm_solvation.as_deref(),
        )
        .map_err(|e| format!("[pcm]/[tddft]: {e}"))
    }
}

impl TddftCfg {
    /// The `solver` key; absent is `auto`, an unknown value an error.
    pub fn solver(&self) -> Result<ferric_tddft::TddftSolver, String> {
        self.solver
            .as_deref()
            .map_or(Ok(ferric_tddft::TddftSolver::Auto), |s| {
                ferric_tddft::TddftSolver::parse_config_str(s)
                    .map_err(|e| format!("[tddft] solver: {e}"))
            })
    }

    /// The `spin` key; absent is singlet, an unknown value an error.
    pub fn spin(&self) -> Result<ferric_tddft::ResponseSpin, String> {
        self.spin
            .as_deref()
            .map_or(Ok(ferric_tddft::ResponseSpin::Singlet), |s| {
                ferric_tddft::ResponseSpin::parse_config_str(s)
                    .map_err(|e| format!("[tddft] spin: {e}"))
            })
    }
}

impl Default for TddftCfg {
    fn default() -> Self {
        Self {
            n_roots: default_n_roots(),
            xc: None,
            c_hf: None,
            solver: None,
            spin: None,
            pcm_solvation: None,
        }
    }
}

#[cfg(test)]
mod tddft_solver_key_tests {
    use super::TddftCfg;
    use ferric_tddft::TddftSolver;

    #[test]
    fn solver_key_is_strict() {
        let with = |s: Option<&str>| TddftCfg {
            solver: s.map(str::to_string),
            ..TddftCfg::default()
        };
        assert_eq!(with(None).solver().unwrap(), TddftSolver::Auto);
        assert_eq!(
            with(Some("Davidson")).solver().unwrap(),
            TddftSolver::Davidson
        );
        assert_eq!(with(Some("dense")).solver().unwrap(), TddftSolver::Dense);
        let e = with(Some("lanczos")).solver().unwrap_err();
        assert!(e.contains("[tddft] solver"), "{e}");
    }

    #[test]
    fn spin_key_is_strict() {
        use ferric_tddft::ResponseSpin;
        let with = |s: Option<&str>| TddftCfg {
            spin: s.map(str::to_string),
            ..TddftCfg::default()
        };
        assert_eq!(with(None).spin().unwrap(), ResponseSpin::Singlet);
        assert_eq!(with(Some("Triplet")).spin().unwrap(), ResponseSpin::Triplet);
        assert_eq!(with(Some("singlet")).spin().unwrap(), ResponseSpin::Singlet);
        let e = with(Some("quintet")).spin().unwrap_err();
        assert!(e.contains("[tddft] spin"), "{e}");
    }
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct ScfCfg {
    #[serde(default = "default_max_iter")]
    pub max_iter: usize,
    #[serde(default = "default_energy_conv")]
    pub energy_conv: f64,
    /// `[scf] energy_conv` was written in the TOML (set by [`load_config`]; false
    /// for a default and for hand-built configs). Gates the noise-floor advisory,
    /// which is about a USER-chosen tolerance.
    #[serde(skip)]
    pub energy_conv_set: bool,
    #[serde(default = "default_density_conv")]
    pub density_conv: f64,
    /// Optional exit test on the largest element of the density change
    /// (ORCA's `TolMaxP`). Unset (the default): the SCF stops on
    /// `density_conv` and `energy_conv` alone, as NWChem and PySCF do. Set it
    /// to `10 × density_conv` for the gate Ferric used before 2026-12-20.
    #[serde(default)]
    pub density_max_conv: Option<f64>,
    #[serde(default = "default_diis_size")]
    pub diis_size: usize,
    /// DIIS family: "pulay" (default), "adiis", or "ediis". ADIIS/EDIIS use an
    /// energy-based extrapolation in the early SCF (switching to Pulay near
    /// convergence) — a convergence aid for hard transition-metal cases.
    pub diis: Option<String>,
    /// Crossover `err_max` below which ADIIS/EDIIS revert to plain Pulay
    /// (ignored for "pulay"). Default 1e-1. If the density stops changing while
    /// the error is still above this level (an energy-DIIS stall), the exit is
    /// refused and the run restarts ONCE on plain Pulay DIIS from a clean
    /// history; a switch at or below the commutator floor (~1e-6) can trigger
    /// that restart on a genuinely converged run, costing a few iterations.
    pub diis_switch_thresh: Option<f64>,
    /// Finite-temperature Fermi-Dirac occupation smearing width σ = k_B·T in
    /// Hartree. Absent/None = integer occupation (default). A convergence aid
    /// for near-degenerate frontier manifolds (metals / TM dimers).
    pub smearing_sigma: Option<f64>,
    /// SCF initial guess: "minao" (default; per-atom blocks, free-atom SCF only
    /// for light main-group atoms), "sad" (an ALIAS of "minao": the free-atom-SCF
    /// SAD guess is not selectable), or "hcore".
    pub guess: Option<String>,
    /// Secondary-basis guess (Q-Chem `BASIS2`): a bundled basis name. The SCF
    /// is converged in it first and projected into the target basis as the
    /// starting point (`ferric_scf::basis2`). Unset = no secondary stage.
    /// With it set, `guess` picks only the secondary SCF's starting point. It
    /// also runs inside the closed-shell DF pre-stage (`df_guess`, on by
    /// default for the post-HF kinds such as rimp2), and re-runs at every
    /// geometry of an optimization or finite-difference Hessian.
    pub guess_basis: Option<String>,
    /// Projection for `guess_basis`: "fock" (default; Q-Chem FOPPROJECTION)
    /// or "overlap" (OVPROJECTION). Setting it without `guess_basis` is an
    /// error.
    pub guess_projection: Option<String>,
    /// Enable the closed-shell second-order (Newton/SOSCF) step in the SCF tail
    /// (sets newton_trigger). Default false.
    #[serde(default)]
    pub soscf: bool,
    /// Opt-in AURORA auxiliary-curvature accelerator (closed-shell RHF only;
    /// default false). Same fixed point as DIIS, measured as a speed-up (fewer
    /// J/K builds), not a convergence rescue.
    #[serde(default)]
    pub aurora: bool,
    /// Opt-in trust-region augmented-Hessian (TRAH) solver, engaged once the
    /// DIIS error drops below this value (RHF and UHF). Absent = off. A
    /// convergence rescue: it wins iterations but costs wall time.
    pub trah_trigger: Option<f64>,
    #[serde(default = "default_integral_thresh")]
    pub integral_thresh: f64,
    /// libint primitive-screening precision for the four-centre integrals:
    /// the SCF J/K, the exact tensor of the correlated methods, gradients,
    /// Hessians and response equations. Omitted = `FERRIC_ERI_PRECISION` if set, else 1e-20 (the
    /// loosest value measured to reach double precision; 1e-14 left up to
    /// 6e-9 Ha in E_J). `0 ≤ p ≤ 1e-8`; 0 disables primitive screening.
    pub eri_precision: Option<f64>,
    /// Where the raw RI-J/K three-index tensor lives: `"auto"` (default),
    /// `"memory"`, `"disk"` or `"direct"`. `auto` keeps it in memory when it
    /// fits `[memory] budget_gb` (packed when only the symmetric half fits),
    /// and otherwise picks disk or recompute from a rate measured on this
    /// machine. `memory` errors when it does not fit; `disk` always spills;
    /// `direct` always recomputes. Omitted: `FERRIC_JK_STORAGE` if set.
    pub jk_storage: Option<String>,
    /// Storage precision of the RI-J three-index tensor: `"f64"` (the
    /// default for every task, functional, size, budget and device) or `"f32"`
    /// (half the memory, f64 accumulation; measured converged-energy shift
    /// +5.4e-6 Ha on danuglipron PBE/def2-SVP). Gradients, optimize, Hessians and
    /// frequencies follow the SCF's value. Ignored without RI-J.
    pub ri_j_precision: Option<String>,
    /// Storage precision of the RI-K (DF-K) V^{-1/2}-dressed three-index
    /// tensor: `"f64"` or `"f32"` (strict). Both store the packed μν
    /// triangle and contract K in f64; `"f64"` gives K bit-for-bit the f64
    /// square tensor of the pre-2026-11-08 default, `"f32"` rounds each stored
    /// element once (a quarter of the square tensor). Omitted = the library
    /// default (`ferric_scf::df_k::RiKPrecision::DEFAULT`). Ignored without
    /// RI-K.
    pub ri_k_precision: Option<String>,
    /// Local RI-K: a tolerance in Hartree, in (0, 1e-2]. Omitted (the
    /// default) leaves the route to `FERRIC_RI_K_LOCAL`, which is off unless
    /// it holds a tolerance. When set, the pair-major RI-K (closed- and
    /// open-shell global hybrids and Hartree-Fock) builds K from the
    /// pivoted Cholesky factor of the density, keeping only nearby factor
    /// elements and orbital columns, under a per-build bound of `tol` on the
    /// change in the exchange energy (`ferric_scf::df_pair::local`). A build
    /// whose bound would exceed `tol` runs the dense K; the molecule's size
    /// plays no part. A range-separated hybrid's two halves share `tol`. No
    /// effect without RI-K.
    pub ri_k_local: Option<f64>,
    /// Nearby auxiliary fits: with `ri_k_local` set, `true` fits each group of
    /// density vectors with the auxiliary functions near it only, at the same
    /// tolerance (`ferric_scf::df_k_nearby`), whatever the molecule's size (it
    /// is slower than the global fit on a compact one). Omitted: `FERRIC_RI_K_LOCAL_AUX`, then off. One
    /// rank, f64, no effect on range-separated hybrids or without RI-K.
    pub ri_k_local_aux: Option<bool>,
    /// Exchange builder: "direct" (default), "link", or "cosx" (seminumerical
    /// COSX exchange). Honoured by RHF, UHF and ROHF. Ignored with a warning
    /// when DF-J/DF-K is active, when the functional uses no exact exchange, or
    /// for a range-separated functional.
    pub k_builder: Option<String>,
    /// Shell-quartet screening bound: `"schwarz"` (default), `"csb"`, or
    /// `"csam"`. Unknown values are a hard error (strict parse, matching every
    /// other string knob in this file — see CLAUDE.md's "config honesty"
    /// section).
    ///
    /// ```text
    ///   "schwarz"  RIGOROUS      Q_µν Q_λσ                                (default)
    ///   "csb"      RIGOROUS      min{ Q_µν Q_λσ, M_µλ M_νσ, M_µσ M_νλ }    Eq. (8)
    ///   "csam"     NON-RIGOROUS  Q_µν Q_λσ · sqrt(max(X_µλ X_νσ, X_µσ X_νλ))
    ///                                                                 Eq. (9)/(11)/(12)
    /// ```
    ///
    /// All three are from Thompson & Ochsenfeld, J. Chem. Phys. 147, 144101
    /// (2017), with `M_µλ = sqrt(|(µµ|λλ)|)` and `X_µλ` the normalised ratio
    /// `max|(µµ|λλ)| / sqrt(|(µµ|µµ)||(λλ|λλ)|)`.
    ///
    /// `"schwarz"` and `"csb"` ARE RIGOROUS UPPER BOUNDS, so choosing between
    /// THEM is NOT an accuracy tradeoff — it is speed-vs-setup-cost. Because
    /// CSB is a `min` that INCLUDES the plain Schwarz product, it can never be
    /// looser than `"schwarz"`, so selecting it cannot discard a quartet that
    /// `"schwarz"` would have kept above threshold. It costs one extra
    /// `nshells²` table (one `(PP|QQ)` quartet per shell pair, geometry-only,
    /// built once per bound construction — NOT per SCF iteration).
    ///
    /// `"csam"` IS NOT A BOUND. The authors explicitly call Eqs. (9)/(11)/(12)
    /// "non-rigorous" in their own voice, and the estimate CAN fall below the
    /// true integral magnitude — so it can discard a quartet carrying real
    /// weight. That makes it an ACCURACY-VS-THRESHOLD TRADEOFF: its error is
    /// controlled by `integral_thresh`, and it grows LINEARLY with system size
    /// at fixed threshold (the paper's Fig. 2). Measured energy errors are
    /// nonetheless small — −0.20 … +1.80 nanohartree at ϑ = 1e-12 (Table V),
    /// 0.05–9.35 µH at ϑ = 1e-10 (Table III) — which is why Psi4 ships CSAM as
    /// its own default (`SCREENING=CSAM`). ferric does NOT: `"schwarz"` remains
    /// the default here, and `"csam"` must be asked for explicitly.
    ///
    /// `"csam"` is refused for SHORT-RANGE (`erfc`) operators with a typed
    /// error naming `"csb"` — the paper's own recommendation for those kernels
    /// (Conclusion, p. 144101-8/9), where the rigorous bound is both available
    /// and excellent. A range-separated functional therefore fails loudly under
    /// `screening = "csam"` rather than silently substituting a different
    /// screen.
    ///
    /// WHERE IT PAYS: the paper states that for the long-range Coulomb
    /// operator "the CSB estimate is no more useful than the QQ estimate for
    /// currently tractable systems" (its Table I reports F_min = 1.000 for CSB
    /// under `1/r12`), and that the win appears for strongly distance-decaying
    /// kernels — `e^(-r12)`, `erfc(ω r12)/r12`. ferric's CLI runs Coulomb, so
    /// expect a small or null win on ordinary HF/hybrid jobs. That is the
    /// literature's own prediction, recorded here before any measurement;
    /// nothing in this feature has been benchmarked.
    ///
    /// SCOPE: this CLI resolves `screening` ONCE and uses the SAME resolved
    /// kind both to build its `SchwarzBounds` (via
    /// `SchwarzBounds::compute_for_screening`, which attaches the CSB `M` or
    /// CSAM `X` table to that value and thereby governs the default
    /// `DirectJ`/`DirectK`/`DirectJK`/`build_jk` path for RHF, UHF and ROHF)
    /// and to populate `RhfConfig::screening` (which governs the LinK path).
    /// `k_builder = "cosx"` consumes no Schwarz table at all, so `screening`
    /// has no effect there — a property of COSX, not a gap in this wiring.
    pub screening: Option<String>,
    /// Long-range (erf) exchange builder of a range-separated functional:
    /// `"fitted"` (default, the erf RI-K fitter), `"cosx"` (COSX on the erf
    /// kernel on the `cosx_grid` grid; `cosx_overlap_fit`, `cosx_backend`,
    /// `cosx_screen_thresh` and `cosx_half_transform` apply; no final-grid
    /// pass) or `"link"` (exact erf LinK every iteration). Closed-shell RKS energies only (`ferric_scf::rsh_lr`).
    pub rsh_lr_exchange: Option<String>,
    /// Anchored exact long-range correction: `"link"` builds the long-range
    /// exchange exactly (erf LinK) at an anchor density and at the converged
    /// density, `rsh_lr_exchange` in between (`ferric_scf::rsh_lr`). Omitted
    /// = off. Closed-shell RKS energies only.
    pub rsh_lr_anchor: Option<String>,
    /// rms ΔD below which the first anchor is set (default 1e-3). Only read
    /// with `rsh_lr_anchor`.
    pub rsh_lr_anchor_threshold: Option<f64>,
    /// Refresh interval `k >= 2` of the adaptively compressed short-range
    /// exchange of a range-separated hybrid: an exact erfc LinK build once
    /// every `k` Fock builds, a frozen low-rank operator in between, and the
    /// converged gate re-checked against an exact Fock matrix
    /// (`ferric_scf::rsh_sr_ace`). Builds the short range exactly (as
    /// `rsh_sr_exchange = "link"` does in Python). Omitted = off. Closed-shell
    /// RKS energies only.
    pub rsh_sr_ace: Option<usize>,
    /// How the exact four-centre route builds J and K: `"auto"` (default:
    /// hold the AO ERIs in memory when they fit a quarter of the memory
    /// budget), `"direct"` (integral-direct every build) or `"incore"` (always
    /// in memory; an error when the store does not fit the budget or the
    /// route is not exact four-centre J and K). RI-J/RI-K, LinK, COSX and
    /// range-separated routes are unaffected. Any other value is an error.
    pub eri: Option<String>,
    /// Internal contraction rotation of generally contracted shells (cc-pVXZ)
    /// in the direct four-centre J/K builder: `"auto"` (both stages),
    /// `"rot1"` (diffuse projection only) or `"off"` (the unrotated builder,
    /// bit for bit). Unset leaves it to `FERRIC_GC_ROTATE`, then `"auto"`.
    /// The exact four-centre builds of the run follow it (the SCF's direct
    /// builders and in-core store, the Newton/stability/response J/K and
    /// the gradient's four-centre derivative integrals on the same
    /// geometry, the KS Z-vector response, `[cas] integrals = "direct"` and
    /// the GW exact exchange); energies move at the screening-noise level.
    /// Any other value, another case included, is an error.
    pub gc_rotation: Option<String>,
    /// How the direct four-centre J/K builds digest each computed quartet
    /// block: `"pair"` (the bra-pair-local digest, the default) or
    /// `"legacy"` (the 8-fold image scatter of earlier releases, bit for
    /// bit). Unset leaves it to `FERRIC_JK_DIGEST`, then `"pair"`. The two
    /// agree to ~1e-14 relative in J and K (~1e-12 Ha in energies). The
    /// direct builds of the run follow it (the SCF's builders, the
    /// Newton/stability/response J/K on the same geometry, the KS Z-vector
    /// response, `[cas] integrals = "direct"` and the GW exact exchange). Any
    /// other value, another case included, is an error.
    pub jk_digest: Option<String>,
    /// Shared-primitive kernel of the contraction-rotated direct J/K walk:
    /// `"auto"` (the `(ss|ss)` and `(ss|sp)` quartets of generally
    /// contracted groups from one pass over their union primitives) or
    /// `"off"` (libint for every quartet, bit for bit). Unset leaves it to
    /// `FERRIC_GC_KERNEL`, then `"auto"`. Effective only where the rotated
    /// walk runs (`gc_rotation` not `"off"`, a generally contracted basis)
    /// with `jk_digest = "pair"`; energies move by about 1e-12 Ha. The
    /// SCF's closed- and open-shell direct builds follow it. Any other value,
    /// another case included, is an error.
    pub gc_kernel: Option<String>,
    /// Relativistic core Hamiltonian: `"x2c1e"` (spin-free X2C-1e, as PySCF
    /// `sfx2c1e()`), or unset for the nonrelativistic one. Energies only
    /// (`task = "energy"`), for the kinds in `X2C_KINDS`; all-electron bases
    /// only (an ECP atom is an error); not with `[cell]`. Same as the Python
    /// `relativistic=` kwarg. Any other value is an error.
    pub relativistic: Option<String>,
    /// COSX exchange grid (the SCF grid),
    /// `cosx_grid = { radial = 35, angular = 194, prune = "sgx" }`. Omitted =
    /// `ferric_scf::cosx_k::CosxConfig::default()` (see `site/src/methods/scf.md`,
    /// "Choosing how exchange is built"). `angular` is a tabulated Lebedev order
    /// (6/14/26/50/110/194/302/434/590), and with `prune = "sgx"` the PEAK of an
    /// ORCA-GridX-like row (50/110/194/302/434/590). A table WITHOUT `prune` is
    /// a FLAT grid. Unknown prune spellings and setting this with any
    /// `k_builder` other than "cosx" are hard errors.
    pub cosx_grid: Option<CosxGridCfg>,
    /// COSX final-grid pass on/off: after convergence, exchange is evaluated
    /// once more on a larger grid at the converged density (Psi4/ORCA style,
    /// non-self-consistent) and the run reports that energy. Omitted = on (the
    /// library default; ROHF/ROKS, which has no final pass, skips it with a
    /// note). `true` without `cosx_final_grid` uses
    /// `ferric_scf::cosx_k::COSX_DEFAULT_FINAL_GRID`; `false` with an explicit
    /// `cosx_final_grid` is a hard error. Gradients and
    /// frequencies run without it; an optimization runs it once, at the
    /// geometry it ends on.
    pub cosx_final_pass: Option<bool>,
    /// The COSX final grid, same table as `cosx_grid`. Setting it turns the
    /// final pass on.
    pub cosx_final_grid: Option<CosxGridCfg>,
    /// COSX SCF grid schedule (ORCA style). `true` runs the early iterations
    /// on the coarse pruned sgx (25,110) grid
    /// (`ferric_scf::cosx_schedule::COSX_DEFAULT_COARSE_GRID`), switches to
    /// `cosx_grid` once the incoming max|ΔD| < 1e-3
    /// (`COSX_DEFAULT_SWITCH_DP_MAX`), and accepts convergence only on the
    /// `cosx_grid`; the final pass is unchanged. Omitted / `false` = every
    /// iteration on `cosx_grid`. RHF/RKS and UHF/UKS only (ROHF/ROKS refuse
    /// it). Setting it with `k_builder != "cosx"` is a hard error.
    pub cosx_grid_schedule: Option<bool>,
    /// COSX overlap fit (Izsák–Neese). Omitted = `true`. At (50,110) the fit
    /// took the isodesmic reaction-energy error 0.2068 -> 0.0190 kcal/mol
    /// (water-favourable set); it is net-NEGATIVE on grids coarser than
    /// (50,110). Setting this with `k_builder != "cosx"` is a hard error.
    pub cosx_overlap_fit: Option<bool>,
    /// COSX 3c1e kernel: `"md3c1e"` (default; batched McMurchie–Davidson) or
    /// `"cosx-a"` (per-point libint2, 3.2–3.5x slower; the cross-check backend,
    /// exact vs md3c1e to ~1e-15). Unknown values and setting this with
    /// `k_builder != "cosx"` are hard errors.
    pub cosx_backend: Option<String>,
    /// COSX density-driven shell-pair screen threshold (md3c1e backend): a
    /// shell pair is evaluated for a grid sub-batch iff
    /// `bound(A^g) * max|F| >= cosx_screen_thresh`. Omitted =
    /// `ferric_scf::cosx_k::COSX_DEFAULT_SCREEN_THRESH` (1e-7: the loosest
    /// value whose K error stays < 1e-6 on water/cc-pVDZ and butane/def2-SVP,
    /// i.e. >= 100x below the (50,110) grid error). `0.0` disables the screen
    /// (bit-identical to unscreened). Negative values, and setting this with
    /// `k_builder != "cosx"` or `cosx_backend = "cosx-a"`, are hard errors.
    pub cosx_screen_thresh: Option<f64>,
    /// COSX block half transforms: `"sparse"` (default; per block only the
    /// active AOs `A`, the D-significant rows `Λ` and the kernel-touched
    /// shells `B` enter `F = D X` / `Ktilde += X G^T` / `S_num = X X^T`) or
    /// `"dense"` (the full `nbf` GEMMs — the byte-identical cross-check path).
    /// Unknown values and setting this with `k_builder != "cosx"` are hard
    /// errors.
    pub cosx_half_transform: Option<String>,
    /// COSX precision-router threshold multiplier `m` (`tau = m *
    /// cosx_screen_thresh`; Laqua/Kussmann/Ochsenfeld JCP 154, 214116 (2021)
    /// seed `1e5`). Float >= 0. Read only with `k_builder = "cosx"`,
    /// `[gpu] precision = "mixed"` and `cosx-kern` in `mixed_kernels`;
    /// set in any other configuration it is a hard error. Omitted = `1e5`
    /// when those conditions hold (and the md3c1e backend with a positive
    /// screen is in use), else `0` (router off). It only classifies and
    /// counts: K is unchanged.
    pub cosx_fp64_multiplier: Option<f64>,
    /// Aux basis for density-fitted Coulomb (RI-J), or `""` / `"exact"` /
    /// `"none"` / `"off"` / `"conventional"` for conventional four-centre J
    /// (see [`ScfCfg::df_j_aux_resolved`]). Omitted = [`Config::omitted_scf_jk`]:
    /// four-centre for an energy.
    pub df_j_aux: Option<String>,
    /// As `df_j_aux`, for exchange (RI-K).
    pub df_k_aux: Option<String>,
    /// MP2-family kinds (`scf_jk` in `crate::methods`) with task = "energy", and
    /// rimp2 / oo-rimp2 with task = "optimize": how the reference SCF builds
    /// J/K, `"exact"`, `"rijk"` (RI-J + RI-K) or
    /// `"rijcosx"` (RI-J + COSX K). The same rule as the Python `scf_jk`
    /// kwarg (`ferric_scf::scf_jk`). Omitted = [`Config::omitted_scf_jk`]:
    /// exact for an energy; for an optimization or frequencies, RI-JK on the
    /// JK-fit set matched to the orbital basis, or exact when a key only the
    /// four-centre route reads is set. Python resolves an omitted `scf_jk`
    /// with the same function.
    /// Exclusive with `df_j_aux` / `df_k_aux`; see [`ScfCfg::scf_jk_choice`].
    pub jk: Option<String>,
    /// JK-fitting basis for `jk = "rijk" | "rijcosx"` (bundled name; default
    /// the one matched to the orbital basis,
    /// `ferric_scf::scf_jk::matched_jk_aux`). Never the correlation method's RI aux.
    pub jk_aux: Option<String>,
    /// Optional virtual-virtual block level shift (Ha). The shift is ramped
    /// by the DIIS error (`ferric_scf::closed_shell_level_shift_ramp` /
    /// `open_shell_level_shift_ramp`) so the converged
    /// Fock is the unshifted stationary point. A
    /// value of 0.2 is a useful default for OH-like doublets at LDA/PBE
    /// where DIIS otherwise plateaus.
    pub level_shift: Option<f64>,
    /// Maximum-Overlap Method: pin the occupied set by AO-overlap with the
    /// previous iteration's occupation after this many DIIS iterations
    /// (0 = aufbau throughout). Fixes occupied-set flip-flop non-convergence.
    #[serde(default)]
    pub mom_after_iter: usize,
    /// Which occupied set MOM compares against: `"previous"` (default; the
    /// set accepted at the previous iteration, from iteration
    /// `mom_after_iter + 1`) or `"initial"` (the starting occupied block,
    /// held from the first iteration; UHF/UKS only, requires
    /// `mom_after_iter = 0` and no `stability_descent`). Same as the Python
    /// `run_uhf(mom_reference=)`. The library refuses the unsupported
    /// combinations when the SCF starts.
    #[serde(default)]
    pub mom_reference: Option<String>,
    /// SCF convergence ladder: a sequence of `[[scf.ladder]]` rungs walked in
    /// order (density carried forward unless a rung sets `restart = true`),
    /// stopping at the first converged rung. Empty (default, no `[[scf.ladder]]`
    /// tables in the TOML) falls back to `ferric_scf::ladder::default_ladder()`
    /// at `build_ladder` time.
    #[serde(default)]
    pub ladder: Vec<LadderRungCfg>,
    /// Print one line per SCF iteration to stdout while the job runs (energy,
    /// ΔE, density/DIIS error) — live progress for a long-running job. Default
    /// `false` (unchanged, silent-until-done output). The CLI's `--verbose`/
    /// `-v` flag ORs into this, so either the TOML key or the flag turns it on;
    /// this key lets a queued/batch job opt in without changing the invocation
    /// command. See `ferric_scf::rhf::RhfConfig::verbose`.
    #[serde(default)]
    pub verbose: bool,
    /// Two-stage "DF guess" SCF (Psi4's "Andy trick 2.0"): converge a
    /// density-fitted J/K SCF first, then hand its density to a fresh
    /// exact-4-index-integral SCF. See
    /// `ferric_scf::ladder::solve_rhf_with_df_guess`.
    ///
    /// **Default `true`** (matching Psi4, whose `DF_SCF_GUESS` also defaults
    /// on). Mathematically innocuous: the DF stage only produces a starting
    /// DENSITY; the exact stage still determines the reported energy and
    /// orbitals, so the converged answer is unchanged (measured: benzene/aTZ
    /// -230.7808857506 either way, 1e-10 agreement) — only the iteration count
    /// changes. Measured 1.93x at benzene/aug-cc-pVTZ (759.69 -> 393.85 s),
    /// cutting 12 exact iterations to 7 DF + 6 exact.
    ///
    /// Set `false` to restore the pre-feature path, which is byte-identical to
    /// before this existed (no DF pre-stage is constructed at all).
    ///
    /// SCOPE: closed shell only (`mol.multiplicity == 1`; open-shell falls
    /// through untouched). The correlated kinds (`rimp2` and friends) run it
    /// before their reference SCF. `rhf`/`ksdft` run it once before the
    /// convergence ladder (`ferric_scf::ladder::solve_rhf_ladder_with_df_guess`),
    /// decided by `ferric_scf::ladder::DfGuessPlan::decide`: unset runs it
    /// only where the SCF has a four-centre build to save and no starting
    /// point of its own; an explicit `true` that cannot apply is an error.
    /// `None` = not set by the user (defaults ON — see `df_guess_enabled`).
    ///
    /// Deliberately `Option<bool>` rather than `bool`: once `df_guess` defaults
    /// to TRUE, a plain `bool` cannot distinguish "the user asked for it" from
    /// "it defaulted on", and the `df_guess`/`df_increments` mutual-exclusion
    /// check then fires for anyone who sets only `df_increments = true` —
    /// making that feature unusable without also writing `df_guess = false`.
    /// CI caught exactly that (`scf_df_increments_key_parses_and_defaults_off`
    /// panicked in `df_increments_aux_resolved`). Keeping the user's intent
    /// distinguishable lets `df_increments` win over a DEFAULTED `df_guess`
    /// while still rejecting an EXPLICIT request for both.
    #[serde(default)]
    pub df_guess: Option<bool>,
    /// Auxiliary (JK-fit) basis for the `df_guess` pre-stage only. Omitted =
    /// `ferric_scf::ladder::DF_GUESS_DEFAULT_AUX` ("def2-universal-jkfit").
    /// Ignored (with a hard error) when `df_guess = false`, matching the
    /// project's cosx_*-style config-honesty convention: a knob that would
    /// silently do nothing is refused rather than accepted.
    pub df_guess_aux: Option<String>,
    /// Opt-in DF-corrected incremental Fock SCF: after a DF-guess pre-stage
    /// builds a density D0, do ONE exact 4-index Fock build F_ex(D0), then run
    /// a cheap DF-corrected inner loop on F(D) = F_ex(D0) + F_DF(D - D0)
    /// before a mandatory final exact build (+ exact cleanup iterations if
    /// needed) produces the reported answer. Default `false` — with this off,
    /// this mechanism is not constructed at all and the SCF path is
    /// byte-identical to before this feature existed. Mutually exclusive with
    /// `df_guess` (this subsumes it — the DF-guess pre-stage is always run as
    /// part of this mechanism); setting both is a hard error. See
    /// `ferric_scf::df_increments::solve_rhf_with_df_increments`.
    #[serde(default)]
    pub df_increments: bool,
    /// Auxiliary (JK-fit) basis for BOTH the `df_increments` pre-stage AND its
    /// DF-corrected inner-loop builders. Omitted =
    /// `ferric_scf::ladder::DF_GUESS_DEFAULT_AUX` ("def2-universal-jkfit").
    /// Ignored (with a hard error) when `df_increments = false`.
    pub df_increments_aux: Option<String>,
    /// Run a stability analysis after the SCF converges, and report whether
    /// the converged solution is a minimum or a SADDLE POINT. Default `false`
    /// — the check costs a Davidson eigensolve whose every matvec is a J/K
    /// build, and with it off the SCF path is bit-identical to a build with no
    /// stability support at all.
    ///
    /// DIAGNOSTIC ONLY: an instability prints a warning naming λ_min and the
    /// remedy, and never makes the run fail — a deliberately-unstable state (a
    /// cDFT diabat, a MOM excited state) is a legitimate thing to compute.
    ///
    /// SCOPE: on an RHF/HF run BOTH checks run and both verdicts are printed —
    /// INTERNAL (the singlet channel: is this RHF solution an RHF minimum?)
    /// and EXTERNAL RHF→UHF (the triplet channel: does breaking spin symmetry
    /// lower the energy?). They routinely disagree, and that disagreement is
    /// the point: water / 6-31G at r(OH) = 2.0 Å is internally stable
    /// (+1.97e-2) and externally a saddle (−3.07e-1), with a broken-symmetry
    /// UHF state 0.22 Ha lower. RKS runs get the internal verdict only (the
    /// triplet XC kernel f_αα − f_αβ does not exist in this workspace, printed
    /// as a skip). UHF/UKS get the internal verdict, which already spans the
    /// independent α/β rotations. ROHF/ROKS, range-separated functionals and
    /// meta-GGAs are SKIPPED entirely with a printed reason rather than
    /// analysed with the wrong operator. See `ferric_scf::stability`.
    #[serde(default)]
    pub check_stability: bool,
    /// State selection: after convergence, check internal stability and, if
    /// the solution is a SADDLE of the orbital Hessian (UHF, or the RHF
    /// singlet channel), follow the downhill eigenvector and re-converge,
    /// keeping the lowest state (`RhfConfig::scf_stability_descent`). Default
    /// `false`.
    ///
    /// Same semantics as the Python `run_uhf(stability_descent=True)`: it
    /// turns on `check_stability` as well, because the descent acts on that
    /// verdict. Costs one Davidson per converged solve plus one SCF per
    /// descent taken. Needed where the default guess lands on a saddle (O2
    /// triplet/STO-3G and N2+/6-31G with UHF; N2 at 1.6 Å/def2-SVP with RHF).
    ///
    /// SCOPE: `task = "energy"` with `kind = "rhf"`, `"uhf"` or `"ksdft"`.
    /// A KS functional with no stability verdict (range-separated, meta-GGA)
    /// skips the descent with a printed reason. ROHF has no implemented
    /// orbital Hessian, so `rohf` and every other kind refuse the key (see
    /// [`Config::validate_cli_wired_keys`]).
    #[serde(default)]
    pub stability_descent: bool,
    /// Iterations of the stability eigensolve (`check_stability`,
    /// `stability_descent`, `[cdft] stability_descent`). Default `100`. A
    /// solve that reaches them without confirming its lowest eigenvalue goes
    /// on once with twice the iterations and, if the memory budget holds it,
    /// twice the subspace; only then is the verdict INDETERMINATE. An error
    /// when no stability check runs. (`max_iter` is the SCF's own cap.)
    pub stability_max_iter: Option<usize>,
    /// Vectors that eigensolve holds before it restarts, at least 4. Default
    /// `40`. Same scope as `stability_max_iter`.
    pub stability_max_subspace: Option<usize>,
    /// Point-group-blocked closed-shell RHF (issue #294): detect the Abelian
    /// subgroup, symmetrize and reorient the geometry, and block the Fock
    /// diagonalization by irrep. Default `false` (byte-identical to today).
    ///
    /// SCOPE: `kind = "rhf"` (Hartree-Fock, or RKS with `[dft] functional`) or
    /// `kind = "ksdft"`, `task = "energy"`, singlet, no `[dft] dispersion`, no
    /// `[cell]`/`[qmmm]`. Under RKS the KS grid is built in the symmetry frame,
    /// where it is exactly symmetric; a partially filled degenerate shell
    /// needs `irrep_nelec`. The reported energy is that of the SYMMETRIZED
    /// geometry; the printout states the symmetrization shift. Vector outputs
    /// are not produced in this mode.
    #[serde(default)]
    pub symmetry: bool,
    /// Per-irrep electron counts, `{ A1 = 4, B2 = 2, ... }` (requires
    /// `symmetry = true`): pins the occupation instead of aufbau across
    /// irreps. Listed counts must be even; unlisted irreps follow aufbau.
    pub irrep_nelec: Option<std::collections::BTreeMap<String, usize>>,
    /// Write the converged reference SCF of a correlated kind to this path
    /// (`ferric_scf::checkpoint` NPZ), before the correlated stage runs, so
    /// a later run can read it with `read_reference`. Scope and refusals:
    /// [`Config::validate_reference_io`].
    pub save_reference: Option<String>,
    /// Read the reference SCF from a `save_reference` file instead of
    /// solving it: no SCF iteration runs. The file must be the calculation
    /// this run would solve (molecule, basis, spin, every setting that moves
    /// the SCF's numbers, the route that converges it, this build); anything
    /// else is an error, never a fallback to a fresh SCF.
    pub read_reference: Option<String>,
    /// Accept a `read_reference` file written by another build, or by a
    /// build not provably the same (dirty tree, unknown commit). Default
    /// `false`; the run prints and logs that the override was used.
    #[serde(default)]
    pub read_reference_other_build: bool,
    /// Save AND reuse the reference SCF through one file: when the file
    /// exists it is read exactly as `read_reference` reads it (a file for
    /// another calculation is an error; it is never overwritten and the SCF
    /// is never re-solved in its place); when it does not, the SCF is solved
    /// and saved there, as `save_reference` does. A job killed in its
    /// correlated stage then restarts without re-solving the SCF. Mutually
    /// exclusive with `save_reference` and `read_reference`.
    pub reference_file: Option<String>,
}

impl Default for ScfCfg {
    fn default() -> Self {
        ScfCfg {
            max_iter: default_max_iter(),
            // Match the library convergence gate (rhf::scf_converged): density_conv
            // is the tight (reachable) ΔP signal, energy_conv a loose
            // "not-descending" bound. A tight energy_conv is met only by chance once
            // dE reaches its noise floor (measured: ~1e-9 Ha at 240 functions for
            // exact J/K, ~1e-12 Ha with RI-JK at 264 functions), so it costs iterations.
            energy_conv: 1e-3,
            energy_conv_set: false,
            density_conv: 1e-6,
            density_max_conv: None,
            diis_size: 8,
            diis: None,
            diis_switch_thresh: None,
            smearing_sigma: None,
            guess: None,
            guess_basis: None,
            guess_projection: None,
            soscf: false,
            aurora: false,
            trah_trigger: None,
            integral_thresh: 1e-12,
            eri_precision: None,
            jk_storage: None,
            ri_j_precision: None,
            ri_k_precision: None,
            ri_k_local: None,
            ri_k_local_aux: None,
            k_builder: None,
            screening: None,
            rsh_lr_exchange: None,
            rsh_lr_anchor: None,
            rsh_lr_anchor_threshold: None,
            rsh_sr_ace: None,
            eri: None,
            gc_rotation: None,
            jk_digest: None,
            gc_kernel: None,
            relativistic: None,
            cosx_grid: None,
            cosx_final_pass: None,
            cosx_final_grid: None,
            cosx_grid_schedule: None,
            cosx_overlap_fit: None,
            cosx_backend: None,
            cosx_screen_thresh: None,
            cosx_half_transform: None,
            cosx_fp64_multiplier: None,
            df_j_aux: None,
            df_k_aux: None,
            jk: None,
            jk_aux: None,
            level_shift: None,
            mom_after_iter: 0,
            mom_reference: None,
            ladder: Vec::new(),
            verbose: false,
            df_guess: None,
            df_guess_aux: None,
            df_increments: false,
            df_increments_aux: None,
            check_stability: false,
            stability_descent: false,
            stability_max_iter: None,
            stability_max_subspace: None,
            symmetry: false,
            irrep_nelec: None,
            save_reference: None,
            read_reference: None,
            read_reference_other_build: false,
            reference_file: None,
        }
    }
}

/// `[scf] cosx_grid = { radial = .., angular = .., prune = .. }` — a COSX
/// exchange grid (also the shape of `cosx_final_grid`). `prune` omitted =
/// flat; `"sgx"` = the pruned COSX scheme; `"none"` = flat.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct CosxGridCfg {
    pub radial: usize,
    pub angular: usize,
    pub prune: Option<String>,
}

impl CosxGridCfg {
    fn to_grid(&self, key: &str) -> Result<ferric_dft::grid::AtomicGridConfig, String> {
        ferric_scf::cosx_k::grid_from_parts(self.radial, self.angular, self.prune.as_deref())
            .map_err(|e| format!("[scf] {key}: {e}"))
    }
}

impl Config {
    /// `[scf] symmetry` / `irrep_nelec` scoping: only the closed-shell RHF and
    /// RKS energy runs are wired. Everything else is refused by name, because the
    /// blocked solver works in a rotated frame and a consumer assuming the
    /// input frame (gradient, optimizer, post-HF, properties) would be wrong.
    pub fn validate_symmetry_keys(&self) -> Result<(), String> {
        let s = &self.scf;
        if !s.symmetry && s.irrep_nelec.is_none() {
            return Ok(());
        }
        if !s.symmetry {
            return Err("[scf] irrep_nelec requires [scf] symmetry = true".to_string());
        }
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        let refuse = |why: String| Err(format!("[scf] symmetry = true: {why}"));
        if !methods::entry(kind).is_laddered() {
            return refuse(format!(
                "wired for method.kind = \"rhf\" (Hartree-Fock, or RKS with [dft] functional) and \
                 \"ksdft\" only; got kind = \"{kind}\". Post-HF, double-hybrid and open-shell \
                 drivers are not blocked. Remove the key."
            ));
        }
        if self.dft.dispersion.is_some() {
            return refuse(
                "[dft] dispersion is not supported: the blocked solve reports the SCF energy \
                 only. Remove the key (or symmetry = true)."
                    .to_string(),
            );
        }
        if task != "energy" {
            return refuse(format!(
                "task = \"energy\" only (got \"{task}\"): the blocked SCF runs in a rotated, \
                 symmetrized frame, so gradients, optimizers and frequencies would be \
                 expressed in the wrong frame. Remove the key."
            ));
        }
        if self.molecule.multiplicity != 1 {
            return refuse(format!(
                "closed-shell singlets only (multiplicity = {}); UHF/ROHF blocking is not implemented",
                self.molecule.multiplicity
            ));
        }
        if self.cell.is_some() || self.qmmm.is_some() {
            return refuse("not available with [cell] or [qmmm]".to_string());
        }
        // The blocked solve is a single plain SCF: no convergence ladder, no
        // DF pre-stages, no second-order/orbital-Hessian steps, no COSX.
        let unsupported = [
            (!s.ladder.is_empty(), "[[scf.ladder]]"),
            (s.df_guess == Some(true), "[scf] df_guess"),
            (s.df_increments, "[scf] df_increments"),
            (s.soscf, "[scf] soscf"),
            (s.aurora, "[scf] aurora"),
            (s.trah_trigger.is_some(), "[scf] trah_trigger"),
            (
                s.runs_stability_check(),
                "[scf] check_stability / stability_descent",
            ),
            (s.smearing_sigma.is_some(), "[scf] smearing_sigma"),
            (s.mom_after_iter > 0, "[scf] mom_after_iter"),
            (s.mom_reference.is_some(), "[scf] mom_reference"),
            (s.k_builder_is_cosx(), "[scf] k_builder = \"cosx\""),
        ];
        if let Some((_, key)) = unsupported.iter().find(|(set, _)| *set) {
            return refuse(format!(
                "{key} is not supported: the blocked SCF is one plain solve with no \
                 convergence-ladder escalation, DF pre-stage, second-order step or COSX. \
                 Remove the key (or symmetry = true)."
            ));
        }
        Ok(())
    }
}

/// The tasks that differentiate the analytic correlated gradient: the
/// optimizer follows it, a frequency run central-differences it.
pub(crate) fn is_gradient_task(task: &str) -> bool {
    matches!(task, "optimize" | "frequencies")
}

/// Whether `kind` / `task` differentiates the RI-MP2-family gradient on an
/// exact or an RI-JK reference that it solves at each geometry.
fn is_mp2_gradient(kind: &str, task: &str) -> bool {
    methods::entry(kind).gradient_reference == GradientReference::ExactOrRiJk
        && is_gradient_task(task)
}

/// Whether `[scf] jk` governs the reference SCF of `kind` / `task`: the
/// energies of the kinds that read it, and the MP2 and OO-RI-MP2 gradients,
/// which differentiate an exact or an RI-JK reference
/// (`ferric_mp2::oo_rimp2_gradient::oo_ri_mp2_gradient` for OO-RI-MP2).
pub(crate) fn scf_jk_governs(kind: &str, task: &str) -> bool {
    let m = methods::entry(kind);
    let gradient = m.gradient_takes_scf_jk() && is_gradient_task(task);
    m.scf_jk && (task == "energy" || gradient)
}

/// The resolved `jk` routes a method refuses: OO-RI-MP2 has no COSX route
/// (it rebuilds J/K on the reference's four-centre or RI-JK route), and the
/// RI-MP2 gradient has no COSX exchange response.
fn refuse_scf_jk_for_kind(
    kind: &str,
    task: &str,
    jk: &ferric_scf::scf_jk::ScfJk,
) -> Result<(), String> {
    use ferric_scf::scf_jk::{ScfJkKeys, ScfJkMode, OO_BUILDS_EXACT_OR_RIJK};
    if methods::entry(kind).gradient_reference == GradientReference::Optimized {
        jk.require_exact_or_rijk(ScfJkKeys::CLI, OO_BUILDS_EXACT_OR_RIJK)?;
    }
    if is_mp2_gradient(kind, task) && jk.mode == ScfJkMode::RiJCosx {
        return Err(format!(
            "[scf] jk = \"rijcosx\" is refused for method.kind = \"{kind}\", task = \
             \"{task}\": the RI-MP2 gradient has no COSX exchange response. Use [scf] \
             jk = \"exact\" or \"rijk\""
        ));
    }
    Ok(())
}

/// Whether the gradient of `kind` / `task` solves its own reference SCF at
/// each geometry, on the run's `[scf]` settings
/// (`ferric_scf::scf_jk::ReferenceScf`, carried by `ScfJk` and
/// `ferric_rpa::gradient::RpaGradientRoute`).
pub(crate) fn re_solves_reference(kind: &str, task: &str) -> bool {
    methods::entry(kind).gradient_solves_reference() && is_gradient_task(task)
}

impl Config {
    /// `[scf] density_conv` when the input sets it, `None` when it is left to
    /// the run's default. A config with no raw text (not from
    /// [`load_config`]) counts any value but the default as set.
    pub(crate) fn written_density_conv(&self) -> Option<f64> {
        self.written_scf(
            "density_conv",
            self.scf.density_conv,
            default_density_conv(),
        )
    }

    /// `[scf] integral_thresh` under the same rule. A written value holds for
    /// every build; an omitted one tightens the build the SCF converges on.
    pub(crate) fn written_integral_thresh(&self) -> Option<f64> {
        self.written_scf(
            "integral_thresh",
            self.scf.integral_thresh,
            default_integral_thresh(),
        )
    }

    fn written_scf(&self, key: &str, value: f64, default: f64) -> Option<f64> {
        let written = self
            .written_keys
            .get("scf")
            .is_some_and(|keys| keys.contains_key(key));
        (written || value != default).then_some(value)
    }

    /// The warning for an explicit `[scf] density_conv` looser than the
    /// reference SCF of an analytic correlated gradient takes by default.
    pub(crate) fn loose_gradient_density_conv_warning(&self) -> Option<String> {
        if !re_solves_reference(&self.method.kind, &self.method.task) {
            return None;
        }
        ferric_scf::scf_jk::ReferenceScf::loose_density_conv_warning(
            "[scf] density_conv",
            self.written_density_conv()?,
        )
    }
}

impl ScfCfg {
    /// The reference-file keys (`save_reference`, `read_reference`,
    /// `reference_file`, `read_reference_other_build`) as the shared resolver
    /// the Python drivers use too.
    pub fn reference_keys(&self) -> crate::reference_io::ReferenceKeys {
        crate::reference_io::ReferenceKeys {
            save: self.save_reference.clone(),
            read: self.read_reference.clone(),
            reuse: self.reference_file.clone(),
            other_build: self.read_reference_other_build,
        }
    }

    /// The first `[scf]` key set that only the four-centre route reads
    /// (`k_builder`, `eri`, `screening`, `df_increments`, `df_guess = true`,
    /// `df_guess_aux`): with one of them an omitted `jk` stays exact, so an
    /// input that worked on the four-centre default keeps working unchanged.
    /// Not `jk_digest`, `gc_rotation` or `gc_kernel`: they change only the
    /// last bits of whatever four-centre builds the route runs (and are inert
    /// on a fitted one), so they must not move an omitted `jk` off the RI-JK
    /// default (a `gc_rotation` or `gc_kernel` with no four-centre build to
    /// act on warns, `gc_rotation_route_warning`).
    fn exact_route_key(&self) -> Option<&'static str> {
        [
            ("k_builder", self.k_builder.is_some()),
            ("eri", self.eri.is_some()),
            ("screening", self.screening.is_some()),
            ("df_increments", self.df_increments),
            ("df_guess", self.df_guess == Some(true)),
            ("df_guess_aux", self.df_guess_aux.is_some()),
        ]
        .into_iter()
        .find_map(|(key, set)| set.then_some(key))
    }
}

impl ScfCfg {
    /// `[scf] k_builder` parsed (`KBuilderKind::parse`), by
    /// `try_scf_config` as its last fallible step: after loading and the
    /// run's other checks, close to where the solver refused an unknown
    /// spelling.
    pub fn k_builder_kind(&self) -> Result<Option<ferric_scf::options::KBuilderKind>, String> {
        ferric_scf::options::KBuilderKind::parse_opt(self.k_builder.as_deref())
            .map_err(|e| format!("[scf] k_builder: {e}"))
    }

    /// Whether `k_builder` spells COSX, for the load-time checks that read
    /// it as written (to quote it) before `k_builder_kind` refuses an
    /// unknown spelling, which is not COSX here.
    pub fn k_builder_is_cosx(&self) -> bool {
        self.k_builder
            .as_deref()
            .is_some_and(ferric_scf::options::KBuilderKind::spells_cosx)
    }

    /// `aurora` / `trah_trigger` scoping: AURORA is closed-shell RHF only, TRAH
    /// is wired for RHF and UHF; anything else would silently ignore the key.
    pub fn validate_accelerators(&self, kind: &str, mult: usize) -> Result<(), String> {
        if self.aurora && !(kind == "rhf" && mult == 1) {
            return Err(format!(
                "[scf] aurora = true is closed-shell RHF only (method.kind = \"rhf\", \
                 multiplicity 1); got kind = \"{kind}\", multiplicity {mult}. Remove it."
            ));
        }
        if let Some(t) = self.trah_trigger {
            // The rule (and its message) lives in `TrahTrigger::new`.
            ferric_scf::options::TrahTrigger::new(t).map_err(|e| format!("[scf] {e}"))?;
            if kind != "rhf" && kind != "uhf" {
                return Err(format!(
                    "[scf] trah_trigger is wired for method.kind = \"rhf\" and \"uhf\" only; \
                     got \"{kind}\". Remove it."
                ));
            }
        }
        Ok(())
    }

    /// `[scf] df_j_aux` through the shared spelling parser
    /// (`ferric_scf::rhf::normalize_df_aux`): the opt-out spellings become
    /// the `""` "do not density-fit" sentinel, anything else a trimmed basis
    /// name. `None` stays `None` so the method's default still applies.
    ///
    /// Before this, `""` worked but `"exact"`/`"none"`/`"off"` -- which the
    /// Python `run_dft` accepts -- reached `basis::bundled` as basis names and
    /// failed with "unknown bundled basis: exact".
    pub fn df_j_aux_resolved(&self) -> Result<Option<ferric_scf::options::AuxBasis>, String> {
        parse_aux_key("df_j_aux", self.df_j_aux.as_deref())
    }

    /// Both keys, [`ScfCfg::df_j_aux_resolved`] then
    /// [`ScfCfg::df_k_aux_resolved`].
    #[allow(clippy::type_complexity)]
    pub fn df_aux_resolved(
        &self,
    ) -> Result<
        (
            Option<ferric_scf::options::AuxBasis>,
            Option<ferric_scf::options::AuxBasis>,
        ),
        String,
    > {
        Ok((self.df_j_aux_resolved()?, self.df_k_aux_resolved()?))
    }

    /// As [`ScfCfg::df_j_aux_resolved`], for `[scf] df_k_aux`.
    pub fn df_k_aux_resolved(&self) -> Result<Option<ferric_scf::options::AuxBasis>, String> {
        parse_aux_key("df_k_aux", self.df_k_aux.as_deref())
    }

    /// `[scf] jk` / `jk_aux` resolved by the shared `ferric_scf::scf_jk`
    /// rule, with `omitted` ([`Config::omitted_scf_jk`]) standing in for an
    /// omitted `jk`, or `None` when the rule does not govern this run
    /// ([`scf_jk_governs`]): a kind that does not read it, a task other than "energy" (or the MP2
    /// optimizations), or the explicit `df_j_aux` / `df_k_aux` spelling (the
    /// run is then unchanged).
    ///
    /// Hard errors: `jk_aux` without `jk`; `jk` on a kind that does
    /// not read it or a task other than "energy"; `jk` together with
    /// `df_j_aux` / `df_k_aux` (two spellings of the same fields); every
    /// conflict the shared rule refuses (unknown value, `jk_aux` with
    /// "exact", a `k_builder` the mode would override); and the
    /// paths that would quietly NOT run the fitted reference:
    /// * oo-rimp2 with `jk = "rijcosx"` (it rebuilds J/K at every orbital
    ///   step on a four-centre or RI-JK route only,
    ///   [`ferric_scf::scf_jk::OO_BUILDS_EXACT_OR_RIJK`]) or with a fitted
    ///   `df_j_aux` / `df_k_aux` (spell the fit `jk = "rijk"`);
    /// * a fitted mode with `df_increments` (that SCF uses exact J/K and
    ///   its own aux) or an explicit `df_guess = true` (a DF pre-stage in
    ///   front of a DF SCF only repeats it; a fitted reference skips it).
    pub fn scf_jk_choice(
        &self,
        kind: &str,
        task: &str,
        omitted: &OmittedJk,
    ) -> Result<Option<ferric_scf::scf_jk::ScfJk>, String> {
        use ferric_scf::scf_jk::{ScfJk, ScfJkKeys};
        if !scf_jk_governs(kind, task) {
            if self.jk.is_some() || self.jk_aux.is_some() {
                return Err(format!(
                    "[scf] jk / jk_aux are wired for task = \"energy\" with method.kind = {} \
                     and for method.kind = \"rimp2\" / \"scs-mp2\" / \"att-rimp2\" / \
                     \"scs-mp2-2terfc\" / \"oo-rimp2\" with task = \"optimize\" or \
                     \"frequencies\" only; got \
                     kind = \"{kind}\", task = \"{task}\". Use [scf] df_j_aux / df_k_aux / \
                     k_builder there",
                    methods::kinds(|m| m.scf_jk).join(", ")
                ));
            }
            return Ok(None);
        }
        let explicit_fits = self.df_j_aux.is_some() || self.df_k_aux.is_some();
        if explicit_fits {
            if self.jk.is_some() {
                return Err(
                    "[scf] jk sets the reference SCF's RI-J/RI-K itself, so it cannot be \
                     combined with [scf] df_j_aux / df_k_aux; name the fitting basis with \
                     [scf] jk_aux"
                        .to_string(),
                );
            }
            let (j, k) = self.df_aux_resolved()?;
            let fitted = [j, k].iter().flatten().any(|a| a.fit().is_some());
            let optimized = methods::entry(kind).gradient_reference == GradientReference::Optimized;
            if optimized && fitted {
                return Err(
                    "[scf] df_j_aux / df_k_aux are refused for method.kind = \"oo-rimp2\": \
                     its orbital steps rebuild J/K on a four-centre or RI-JK route only, and \
                     these keys can spell other fits. Use [scf] jk = \"rijk\" (with jk_aux) \
                     for an RI-JK reference"
                        .to_string(),
                );
            }
            return Ok(None);
        }
        let jk = ScfJk::resolve(
            self.jk.as_deref(),
            self.jk_aux.as_deref(),
            self.k_builder.as_deref(),
            omitted,
            ScfJkKeys::CLI,
        )?;
        refuse_scf_jk_for_kind(kind, task, &jk)?;
        if jk.is_fitted() {
            let m = jk.mode.as_str();
            if self.df_increments {
                return Err(format!(
                    "[scf] df_increments cannot be combined with a fitted reference \
                     ([scf] jk = \"{m}\"): df_increments builds exact four-centre J/K \
                     and fits only with its own df_increments_aux, so the run would not be \
                     the {m} SCF. Remove df_increments, or use [scf] jk = \"exact\""
                ));
            }
            if self.df_guess == Some(true) {
                return Err(format!(
                    "[scf] df_guess = true cannot be combined with a fitted reference \
                     ([scf] jk = \"{m}\"): its density-fitted pre-stage only repeats a \
                     density-fitted SCF, so a fitted reference skips it. Remove df_guess"
                ));
            }
        }
        Ok(Some(jk))
    }

    /// Resolve the `[scf] cosx_*` knobs into a `CosxConfig` (strict).
    ///
    /// A `cosx_grid` / `cosx_overlap_fit` / `cosx_backend` key with
    /// `k_builder != "cosx"` is a hard error (a knob that silently did nothing
    /// is exactly what the config-honesty convention forbids); an untabulated
    /// Lebedev order is a hard error here rather than a panic inside the grid
    /// builder; an unknown backend name is a hard error, never a default.
    /// `router_allowed` is the resolved `[gpu]` side, true iff `precision = mixed`
    /// AND `cosx-kern` is in the allowed kernel set
    /// (`GpuSettings::mixed_allows(MixedKernel::CosxKern)`).
    pub fn cosx_config(
        &self,
        router_allowed: bool,
    ) -> Result<ferric_scf::cosx_k::CosxConfig, String> {
        use ferric_scf::cosx_k::{validate_grid, CosxBackend, CosxConfig, CosxHalfTransform};
        let is_cosx = self.reads_cosx();
        let any_cosx_knob = self.cosx_grid.is_some()
            || self.cosx_final_pass.is_some()
            || self.cosx_final_grid.is_some()
            || self.cosx_grid_schedule.is_some()
            || self.cosx_overlap_fit.is_some()
            || self.cosx_backend.is_some()
            || self.cosx_screen_thresh.is_some()
            || self.cosx_half_transform.is_some()
            || self.cosx_fp64_multiplier.is_some();
        if !is_cosx && any_cosx_knob {
            return Err(format!(
                "[scf] cosx_grid / cosx_final_pass / cosx_final_grid / cosx_grid_schedule / cosx_overlap_fit / cosx_backend / cosx_screen_thresh / cosx_half_transform / cosx_fp64_multiplier are set but k_builder = {:?}; they are only read with k_builder = \"cosx\"",
                self.k_builder
            ));
        }
        self.check_lr_cosx_knobs()?;
        let mut cfg = CosxConfig::default();
        let grid = self
            .cosx_grid
            .as_ref()
            .map(|g| g.to_grid("cosx_grid"))
            .transpose()?;
        let final_grid = self
            .cosx_final_grid
            .as_ref()
            .map(|g| g.to_grid("cosx_final_grid"))
            .transpose()?;
        ferric_scf::cosx_k::apply_grid_knobs(&mut cfg, grid, self.cosx_final_pass, final_grid)
            .map_err(|e| format!("[scf] {e}"))?;
        validate_grid(&cfg.grid).map_err(|e| format!("[scf] cosx_grid: {e}"))?;
        cfg.schedule = self
            .cosx_grid_schedule
            .unwrap_or(false)
            .then(ferric_scf::cosx_schedule::CosxGridSchedule::default);
        if let Some(fit) = self.cosx_overlap_fit {
            cfg.overlap_fit = fit;
        }
        if let Some(h) = self.cosx_half_transform.as_deref() {
            cfg.half_transform = CosxHalfTransform::parse_config_str(h)
                .map_err(|e| format!("[scf] cosx_half_transform: {e}"))?;
        }
        if let Some(b) = self.cosx_backend.as_deref() {
            cfg.backend =
                CosxBackend::parse_config_str(b).map_err(|e| format!("[scf] cosx_backend: {e}"))?;
        }
        match self.cosx_screen_thresh {
            Some(t) if !(t >= 0.0) || !t.is_finite() => {
                return Err(format!("[scf] cosx_screen_thresh = {t}: must be a finite value >= 0 (0 disables the screen)"));
            }
            Some(t) if t > 0.0 && cfg.backend == CosxBackend::CosxA => {
                return Err("[scf] cosx_screen_thresh > 0 is implemented for cosx_backend = \"md3c1e\" only; the cosx-a backend runs unscreened".into());
            }
            Some(t) => cfg.screen_thresh = Some(t),
            // The cross-check backend has no batched screen: unscreened, never a refusal from the default.
            None if cfg.backend == CosxBackend::CosxA => cfg.screen_thresh = None,
            None => {}
        }
        cfg.fp64_multiplier = self.resolve_fp64_multiplier(&cfg, router_allowed)?;
        Ok(cfg)
    }

    /// `[scf] cosx_fp64_multiplier`: refused as a dead knob unless the router
    /// can act, defaulted to the seed only when it can.
    fn resolve_fp64_multiplier(
        &self,
        cfg: &ferric_scf::cosx_k::CosxConfig,
        router_allowed: bool,
    ) -> Result<f64, String> {
        use ferric_scf::cosx_k::{CosxBackend, COSX_DEFAULT_FP64_MULTIPLIER};
        let acts =
            cfg.backend == CosxBackend::Md3c1e && matches!(cfg.screen_thresh, Some(t) if t > 0.0);
        match self.cosx_fp64_multiplier {
            Some(m) if !(m >= 0.0) || !m.is_finite() => Err(format!(
                "[scf] cosx_fp64_multiplier = {m}: must be a finite value >= 0 (0 disables the router)"
            )),
            Some(_) if !router_allowed => Err("[scf] cosx_fp64_multiplier requires k_builder = \"cosx\" and [precision] mode = \"mixed\" with cosx-kern in mixed_kernels".into()),
            Some(m) if m > 0.0 && !acts => Err("[scf] cosx_fp64_multiplier > 0 needs cosx_backend = \"md3c1e\" and cosx_screen_thresh > 0 (the router classifies by the screen's bound)".into()),
            Some(m) => Ok(m),
            None if router_allowed && acts => Ok(COSX_DEFAULT_FP64_MULTIPLIER),
            None => Ok(0.0),
        }
    }

    /// Parse the `diis` string into a `DiisFlavor` (strict — unknown values are a
    /// hard error, per the config-honesty convention). Absent = Pulay.
    ///
    /// Returns `Err` rather than panicking: this used to be a `panic!`, so a
    /// typo'd `[scf] diis` aborted the process with a Rust backtrace instead of
    /// a clean error. The parser is shared with `ferric-python`'s `diis=` kwarg.
    pub fn diis_flavor(&self) -> Result<ferric_scf::diis::DiisFlavor, String> {
        match self.diis.as_deref() {
            None => Ok(ferric_scf::diis::DiisFlavor::Pulay),
            Some(s) => ferric_scf::diis::DiisFlavor::parse_config_str(s)
                .map_err(|e| format!("[scf] diis: {e}")),
        }
    }
    /// Resolve `[scf] relativistic` (strict; unset is nonrelativistic).
    pub fn relativistic_resolved(&self) -> Result<Option<ferric_scf::x2c::Relativistic>, String> {
        self.relativistic
            .as_deref()
            .map(ferric_scf::x2c::Relativistic::parse_config_str)
            .transpose()
            .map_err(|e| format!("[scf] {}", ferric_msg(e)))
    }
    /// Resolve `[scf] mom_reference` (strict; unset is `"previous"`).
    pub fn mom_reference_resolved(&self) -> Result<ferric_scf::mom::MomReference, String> {
        self.mom_reference
            .as_deref()
            .map(ferric_scf::mom::MomReference::parse_config_str)
            .transpose()
            .map(Option::unwrap_or_default)
            .map_err(|e| format!("[scf] {}", ferric_msg(e)))
    }
    /// Resolve `[scf] guess` to `RhfConfig::use_sad_guess` (strict). `true`
    /// selects the MINAO guess (the default), `false` the hcore guess; `"sad"`
    /// is an alias of `"minao"` (see `ferric_scf::guess::InitialGuess`).
    /// Unknown values are an error -- before this, any string other than
    /// "hcore" was accepted and silently ran MINAO.
    pub fn use_density_guess(&self) -> Result<bool, String> {
        match self.guess.as_deref() {
            None => Ok(true),
            Some(s) => ferric_scf::guess::InitialGuess::parse_config_str(s)
                .map(|g| g.use_sad_guess())
                .map_err(|e| format!("[scf] guess: {e}")),
        }
    }
    /// Resolve `[scf] guess_basis` / `guess_projection` (strict): an unknown
    /// basis or projection, or a projection without a basis, is an error.
    pub fn guess_basis_config(&self) -> Result<Option<ferric_scf::basis2::GuessBasis>, String> {
        match (
            self.guess_basis.as_deref(),
            self.guess_projection.as_deref(),
        ) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err("[scf] guess_projection is set but guess_basis is not".into()),
            (Some(b), p) => ferric_scf::basis2::GuessBasis::bundled(b, p.unwrap_or("fock"))
                .map(Some)
                .map_err(|e| format!("[scf] guess_basis: {e}")),
        }
    }
    /// The `[scf] jk_storage` policy, strictly parsed.
    pub fn jk_storage_policy(
        &self,
    ) -> Result<Option<ferric_integrals::three_index_source::JkStorage>, String> {
        self.jk_storage
            .as_deref()
            .map(ferric_integrals::three_index_source::JkStorage::parse)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))
    }
    /// The `[scf] ri_j_precision` value, strictly parsed (`None` = default).
    pub fn ri_j_precision_resolved(
        &self,
    ) -> Result<Option<ferric_scf::df_j::RiJPrecision>, String> {
        self.ri_j_precision
            .as_deref()
            .map(ferric_scf::df_j::RiJPrecision::parse_config_str)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))
    }
    /// Whether any exchange band is built by COSX (`k_builder = "cosx"`,
    /// `jk = "rijcosx"` or `rsh_lr_exchange = "cosx"`), so the `cosx_*` keys
    /// are read.
    fn reads_cosx(&self) -> bool {
        self.k_builder_is_cosx() || self.jk.as_deref() == Some("rijcosx") || self.lr_is_cosx()
    }

    /// `rsh_lr_exchange` parses to `"cosx"` (in any case the parser accepts).
    fn lr_is_cosx(&self) -> bool {
        matches!(
            self.rsh_lr_exchange_resolved(),
            Ok(Some(ferric_scf::RshLrExchange::Cosx))
        )
    }

    /// Refuse the final-grid keys with `rsh_lr_exchange = "cosx"`, whatever
    /// `k_builder` says: a range-separated functional does not use the
    /// pluggable K builder, and its long-range COSX band has no final-grid
    /// pass or schedule, so the keys would be accepted and not run.
    fn check_lr_cosx_knobs(&self) -> Result<(), String> {
        let final_keys = self.cosx_final_pass.is_some()
            || self.cosx_final_grid.is_some()
            || self.cosx_grid_schedule.is_some();
        if self.lr_is_cosx() && final_keys {
            return Err(
                "[scf] cosx_final_pass / cosx_final_grid / cosx_grid_schedule are not read \
                 with rsh_lr_exchange = \"cosx\": a range-separated functional does not use \
                 k_builder, and the long-range COSX band has no final-grid pass or schedule"
                    .into(),
            );
        }
        Ok(())
    }

    /// The RI precision keys parse, and the `rsh_lr_*` keys parse and name a
    /// supported route (an anchor on `"link"` is refused: it is already exact).
    fn check_fit_and_exchange_keys(&self) -> Result<(), String> {
        self.ri_j_precision_resolved()?;
        self.ri_k_precision_resolved()?;
        self.ri_k_local_resolved()?;
        let exchange = self.rsh_lr_exchange_resolved()?.unwrap_or_default();
        ferric_scf::rsh_lr::check_route(exchange, self.rsh_lr_anchor_resolved()?)
            .map_err(|e| format!("[scf] {e}"))
    }

    /// `[scf] rsh_sr_ace`'s refresh interval, when set.
    fn check_rsh_sr_ace(&self) -> Result<(), String> {
        match self.rsh_sr_ace {
            Some(k) => ferric_scf::rsh_sr_ace::check_refresh(k)
                .map(drop)
                .map_err(|e| format!("[scf] {e}")),
            None => Ok(()),
        }
    }

    /// The fit-precision, long-range and short-range exchange keys.
    fn check_exchange_keys(&self) -> Result<(), String> {
        self.check_fit_and_exchange_keys()?;
        self.check_rsh_sr_ace()
    }

    /// `[scf] rsh_lr_exchange` parsed (`None` when omitted).
    pub fn rsh_lr_exchange_resolved(&self) -> Result<Option<ferric_scf::RshLrExchange>, String> {
        self.rsh_lr_exchange
            .as_deref()
            .map(ferric_scf::RshLrExchange::parse)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))
    }
    /// `[scf] rsh_lr_anchor` with `rsh_lr_anchor_threshold` parsed (`None`
    /// when omitted); a threshold without an anchor is an error.
    pub fn rsh_lr_anchor_resolved(&self) -> Result<Option<ferric_scf::RshLrAnchor>, String> {
        match self.rsh_lr_anchor.as_deref() {
            Some(a) => ferric_scf::RshLrAnchor::parse(a, self.rsh_lr_anchor_threshold)
                .map(Some)
                .map_err(|e| format!("[scf] {e}")),
            None if self.rsh_lr_anchor_threshold.is_some() => Err(
                "[scf] rsh_lr_anchor_threshold is only read with rsh_lr_anchor = \"link\"".into(),
            ),
            None => Ok(None),
        }
    }
    /// The `[scf] ri_k_precision` value, strictly parsed (`None` = default).
    pub fn ri_k_precision_resolved(
        &self,
    ) -> Result<Option<ferric_scf::df_k::RiKPrecision>, String> {
        self.ri_k_precision
            .as_deref()
            .map(ferric_scf::df_k::RiKPrecision::parse_config_str)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))
    }
    /// `[scf] ri_k_local` checked: `None` when omitted, an error naming the
    /// key for a tolerance outside (0, 1e-2] Hartree.
    pub fn ri_k_local_resolved(&self) -> Result<Option<f64>, String> {
        let tol = self
            .ri_k_local
            .map(ferric_scf::df_pair::local::check_tol)
            .transpose()
            .map_err(|e| format!("[scf] {e}"))?;
        if self.ri_k_local_aux == Some(true) {
            ferric_scf::df_k_nearby::resolve_nearby_tol(Some(true), tol)
                .map_err(|e| e.to_string())?;
        }
        Ok(tol)
    }
    /// `[scf] gc_rotation` parsed: `None` when omitted (the variable and the
    /// default decide), an error naming the key for a value outside
    /// auto | rot1 | off. The one resolver for load-time validation and the
    /// lowering.
    pub fn gc_rotation_resolved(&self) -> Result<Option<ferric_scf::direct_jk::GcRotate>, String> {
        self.gc_rotation
            .as_deref()
            .map(ferric_scf::direct_jk::GcRotate::parse_str)
            .transpose()
            .map_err(|e| format!("[scf] gc_rotation: {e}"))
    }

    /// `[scf] jk_digest` parsed: `None` when omitted (the variable and the
    /// default decide), an error naming the key for a value outside
    /// pair | legacy.
    pub fn jk_digest_resolved(
        &self,
    ) -> Result<Option<ferric_scf::quartet_scatter::JkDigest>, String> {
        self.jk_digest
            .as_deref()
            .map(ferric_scf::quartet_scatter::JkDigest::parse_str)
            .transpose()
            .map_err(|e| format!("[scf] jk_digest: {e}"))
    }

    /// `[scf] gc_kernel` parsed: `None` when omitted (the variable and the
    /// default decide), an error naming the key for a value outside
    /// auto | off.
    pub fn gc_kernel_resolved(&self) -> Result<Option<ferric_scf::direct_jk::GcKernel>, String> {
        self.gc_kernel
            .as_deref()
            .map(ferric_scf::direct_jk::GcKernel::parse_str)
            .transpose()
            .map_err(|e| format!("[scf] gc_kernel: {e}"))
    }

    /// Post-parse validation of the `[scf]` string knobs whose resolution is
    /// otherwise deferred to the point of use. Called from [`load_config`] so
    /// every entry point (CLI and `ferric-batch`) fails before any integral is
    /// computed.
    pub fn validate(&self) -> Result<(), String> {
        self.diis_flavor()?;
        if self.diis_switch_thresh.is_some_and(f64::is_nan) {
            return Err("[scf] diis_switch_thresh must not be NaN".into());
        }
        self.use_density_guess()?;
        self.mom_reference_resolved()?;
        self.relativistic_resolved()?;
        self.gc_rotation_resolved()?;
        self.jk_digest_resolved()?;
        self.gc_kernel_resolved()?;
        self.stability_limits()?;
        if let Some(p) = self.eri_precision {
            (ferric_integrals::engine_pool::ERI_PRECISION_VAR.validate)(&p)
                .map_err(|e| format!("[scf] eri_precision {p:e}: {e}"))?;
        }
        self.jk_storage_policy()?;
        self.check_exchange_keys()?;
        for (i, rung) in self.ladder.iter().enumerate() {
            rung.use_sad_guess()
                .map_err(|e| format!("[[scf.ladder]] rung {i}: {e}"))?;
        }
        Ok(())
    }
    /// The `df_guess` request handed to `ferric_scf::ladder::DfGuessPlan::decide`:
    /// the explicit key, else `Some(false)` under `df_increments`, else `None`
    /// (unset, which defaults ON).
    ///
    /// `df_increments` takes precedence over a DEFAULTED `df_guess` (it runs
    /// its own DF pre-stage internally, so the two would be redundant); an
    /// EXPLICIT `df_guess = true` alongside `df_increments` is still a hard
    /// error, because that is a user asking for two mutually exclusive things
    /// rather than a default colliding with a request.
    pub fn df_guess_request(&self) -> Option<bool> {
        self.df_guess.or(self.df_increments.then_some(false))
    }
    /// Is the DF-guess pre-stage active? [`Self::df_guess_request`], with an
    /// unset key ON.
    pub fn df_guess_enabled(&self) -> bool {
        self.df_guess_request().unwrap_or(true)
    }
    /// Resolve `df_guess_aux` under the config-honesty convention: setting it
    /// while `df_guess = false` would be a silent no-op, so it is a hard
    /// error instead (mirrors `cosx_config`'s treatment of `cosx_*` knobs set
    /// without `k_builder = "cosx"`).
    pub fn df_guess_aux_resolved(&self) -> Result<Option<String>, String> {
        if !self.df_guess_enabled() && self.df_guess_aux.is_some() {
            return Err(format!(
                "[scf] df_guess_aux = {:?} is set but df_guess is off; it is only read with df_guess = true",
                self.df_guess_aux
            ));
        }
        if self.df_guess == Some(true) && self.df_increments {
            return Err(
                "[scf] df_guess = true and df_increments = true are mutually exclusive \
                 (df_increments already runs its own DF-guess pre-stage internally); set only one"
                    .to_string(),
            );
        }
        Ok(self.df_guess_aux.clone())
    }
    /// Resolve `df_increments_aux` under the same config-honesty convention as
    /// `df_guess_aux_resolved`.
    pub fn df_increments_aux_resolved(&self) -> Result<Option<String>, String> {
        if !self.df_increments && self.df_increments_aux.is_some() {
            return Err(format!(
                "[scf] df_increments_aux = {:?} is set but df_increments = false; it is only read with df_increments = true",
                self.df_increments_aux
            ));
        }
        if self.df_guess == Some(true) && self.df_increments {
            return Err(
                "[scf] df_guess = true and df_increments = true are mutually exclusive \
                 (df_increments already runs its own DF-guess pre-stage internally); set only one"
                    .to_string(),
            );
        }
        Ok(self.df_increments_aux.clone())
    }
}

// `default_df_guess()` lived here. Removed 2026-09-16: `df_guess` is now
// `Option<bool>` with a plain `#[serde(default)]` (None = user said nothing),
// and the ON default is carried by `ScfCfg::df_guess_enabled()` instead. That
// is what lets `df_increments` take precedence over a DEFAULTED df_guess while
// an EXPLICIT `df_guess = true` alongside it stays a hard error -- a
// distinction a bare `bool` cannot express. A serde default that materialised
// `true` would erase it.

/// The one SCF iteration cap: the library's `RhfConfig` default (200), so the
/// CLI, the Python layer and the Rust API cannot drift apart again.
fn default_max_iter() -> usize {
    ferric_scf::rhf::RhfConfig::default().max_iter
}
// Match the library convergence gate (rhf::scf_converged): density_conv is the
// tight (reachable) ΔP signal; energy_conv is a LOOSE "not-descending" bound. A
// tight energy_conv is met only by chance once dE reaches its noise floor
// (see `ferric_scf::noise_floor`), so it costs iterations.
fn default_energy_conv() -> f64 {
    ferric_scf::options::DEFAULT_SCF_ENERGY_CONV
}
fn default_density_conv() -> f64 {
    ferric_scf::options::DEFAULT_SCF_DENSITY_CONV
}
fn default_diis_size() -> usize {
    ferric_scf::options::DEFAULT_DIIS_SIZE
}
fn default_integral_thresh() -> f64 {
    ferric_scf::options::DEFAULT_INTEGRAL_THRESH
}

/// One `[[scf.ladder]]` rung. Every field is optional and overrides the
/// corresponding field of the `base` `RhfConfig` passed to
/// [`ScfCfg::build_ladder`] (derived from the flat `[scf]` settings); unset
/// fields inherit from `base`.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LadderRungCfg {
    /// Initial guess for this rung: "minao" | "sad" (alias of "minao") |
    /// "hcore". `None` (default) behaves like "minao". Strict: anything else
    /// -- including the former "sad-smallbasis", which was never wired to the
    /// CLI and silently ran plain MINAO after a warning -- is an error.
    pub guess: Option<String>,
    pub level_shift: Option<f64>,
    pub max_iter: Option<usize>,
    pub df_j_aux: Option<String>,
    pub df_k_aux: Option<String>,
    pub stall_window: Option<usize>,
    pub divergence_tol: Option<f64>,
    /// false (default): inherit the previous rung's final density.
    /// true: discard the incoming density and use this rung's own guess.
    pub restart: bool,
}

impl Default for LadderRungCfg {
    fn default() -> Self {
        Self {
            guess: None,
            level_shift: None,
            max_iter: None,
            df_j_aux: None,
            df_k_aux: None,
            stall_window: None,
            divergence_tol: None,
            restart: false,
        }
    }
}

impl LadderRungCfg {
    /// This rung's `guess`, resolved strictly (see the field doc).
    pub fn use_sad_guess(&self) -> Result<bool, String> {
        match self.guess.as_deref() {
            None => Ok(true),
            Some(s) => ferric_scf::guess::InitialGuess::parse_config_str(s)
                .map(|g| g.use_sad_guess())
                .map_err(|e| format!("guess: {e}")),
        }
    }
}

impl ScfCfg {
    /// The run's stability handling from the two independent keys:
    /// `stability_descent` is [`Stability::Descend`](ferric_scf::options::Stability)
    /// (it acts on the stability verdict, so it implies the check, as the
    /// Python `run_uhf(stability_descent=True)` does), else `check_stability`
    /// is `Check`, else `Off`.
    pub fn stability(&self) -> ferric_scf::options::Stability {
        use ferric_scf::options::Stability;
        if self.stability_descent {
            Stability::Descend
        } else if self.check_stability {
            Stability::Check
        } else {
            Stability::Off
        }
    }

    /// `[scf] stability_max_iter` and `stability_max_subspace`, unset ones at
    /// their defaults.
    pub fn stability_limits(&self) -> Result<ferric_scf::stability::StabilityLimits, String> {
        ferric_scf::stability::StabilityLimits::from_keys(
            self.stability_max_iter,
            self.stability_max_subspace,
        )
        .map_err(|e| format!("[scf] {e}"))
    }

    /// Whether this run computes the stability verdict (`check_stability`
    /// or `stability_descent`; see [`ScfCfg::stability`]).
    pub fn runs_stability_check(&self) -> bool {
        self.stability().checks()
    }

    /// Build the SCF convergence ladder. If no `[[scf.ladder]]` rungs are
    /// configured, returns the built-in `default_ladder()`. Otherwise each
    /// rung starts from `base` (the `RhfConfig` derived from the flat `[scf]`
    /// settings) and overrides the fields the rung specifies.
    pub fn build_ladder(
        &self,
        base: &ferric_scf::rhf::RhfConfig,
    ) -> Result<Vec<ferric_scf::ladder::Rung>, String> {
        use ferric_scf::ladder::Rung;
        if self.ladder.is_empty() {
            // Default escalation, but seeded from the user's [scf] settings
            // (base) so max_iter/energy_conv/density_conv/mom_after_iter/etc.
            // are honored -- a plain `kind = "rhf"`/`kind = "ksdft"` run with
            // no [[scf.ladder]] table must not silently discard the [scf]
            // block.
            //
            // Dispatch on whether `base` carries a functional: `default_ladder_from`
            // hard-codes DF-JK aux unconditionally and does not honor the
            // caller's own `max_iter` on rung 0 (always 60) -- correct for
            // pure-HF heavy-atom divergence, but it starves a hybrid/GGA
            // KS-DFT run of its rung-0 iteration budget (measured: benzene/
            // def2-SVP DF-B3LYP walks the whole 5-rung ladder to MaxIter
            // instead of converging on rung 0 the way `ksdft_ladder` does in
            // ~8s). `ksdft_ladder` is the KS-DFT-specific sibling: it starts
            // rung 0 from the caller's own level_shift/max_iter and carries the
            // DFT grid through every rung. `ferric-python`'s run_dft/run_ksdft
            // paths already call `ksdft_ladder` directly (lib.rs) -- this
            // brings the CLI's `ksdft` path in line with that, instead of
            // silently falling through to the HF-tuned ladder.
            return Ok(if base.xc.is_some() {
                ferric_scf::ladder::ksdft_ladder(base)
            } else {
                ferric_scf::ladder::default_ladder_from(base)
            });
        }
        self.ladder
            .iter()
            .enumerate()
            .map(|(i, r)| -> Result<Rung, String> {
                let mut cfg = base.clone();
                if let Some(v) = r.level_shift {
                    cfg.level_shift = v;
                }
                if let Some(v) = r.max_iter {
                    cfg.max_iter = v;
                }
                // Same spelling parser as `[scf] df_j_aux` / `df_k_aux`.
                if let Some(v) = parse_aux_key("[[scf.ladder]] df_j_aux", r.df_j_aux.as_deref())? {
                    cfg.df_j_aux = Some(v);
                }
                if let Some(v) = parse_aux_key("[[scf.ladder]] df_k_aux", r.df_k_aux.as_deref())? {
                    cfg.df_k_aux = Some(v);
                }
                cfg.stall_window = r.stall_window;
                cfg.divergence_tol = r.divergence_tol;
                cfg.use_sad_guess = r
                    .use_sad_guess()
                    .map_err(|e| format!("[[scf.ladder]] rung {i}: {e}"))?;
                Ok(Rung {
                    config: cfg,
                    restart: r.restart,
                })
            })
            .collect()
    }
}

// ─── Method/section compatibility guards ────────────────────────────────────
//
// Each of these catches a config the CLI used to ACCEPT and then quietly
// answer a different question for: a key that no code path of the selected
// `method.kind`/`task` reads, or a molecule the selected method cannot
// represent. They are pure functions of the config (plus, for the spin
// check, the resolved multiplicity) so they are unit-tested here and called
// from `run()` before any integral is computed.

/// `method.kind`s that accept an open-shell molecule, per task. For
/// `task = "energy"`, `pdep-rpa`/`gw`/`mp2-v` switch to a UHF reference
/// themselves, and `rimp2`/`oo-rimp2` run their unrestricted variants
/// (`u_ri_mp2`/`u_oo_ri_mp2`) on a UHF reference. `att-rimp2` (erfc and
/// terfc), `scs-mp2` and `scs-mp2-2terfc` take the open-shell spin split of
/// `ferric_mp2::u_rimp2::ri_mp2_spin_components_any` (`E_OS = E_αβ`,
/// `E_SS = E_αα + E_ββ`) and `rs-mp2-rpa` the spin-summed U-dRPA, all on a UHF
/// reference (energy only for `rs-mp2-rpa`; the others also have the
/// unrestricted gradient; their local paths stay closed-shell).
/// `laplace-sos-mp2` takes it in its `mo` formulation. `opmp3` runs its
/// own ROHF/ROKS reference, energy only.
/// `tda`/`tddft` run the
/// spin-conserving unrestricted response on a UHF/UKS reference (ROHF/ROKS is
/// refused by `ferric_tddft::run_tddft`). `ksdft` on an open-shell
/// molecule runs UKS (see [`Config::dispatch_kind`]). The gradient paths
/// (`optimize`, `frequencies`) of `rimp2`, `scs-mp2`, `att-rimp2` and
/// `scs-mp2-2terfc` run the unrestricted RI-MP2 gradient on a UHF reference; every other correlated
/// gradient path builds an RHF reference.
fn open_shell_kinds(task: &str) -> &'static [&'static str] {
    match task {
        "energy" => OPEN_SHELL_ENERGY_KINDS,
        "optimize" | "frequencies" => OPEN_SHELL_OPTIMIZE_KINDS,
        _ => OPEN_SHELL_SCF_KINDS,
    }
}

impl Config {
    /// Whether `[dft] dispersion` asks an MP2-based double hybrid
    /// (`b2plyp`, `dsd-pbep86`) for its D3(BJ) set.
    ///
    /// `Ok(false)` when the key is absent. `Ok(true)` for `"d3bj"` or
    /// `"d3(bj)"`: the parameters are the double hybrid's own published
    /// D3(BJ) fit, so an explicit functional name (`"d3bj(pbe)"`) and `mbd` are
    /// errors, never a silent substitution.
    pub fn double_hybrid_d3bj(&self) -> Result<bool, String> {
        let Some(spec) = self.dft.dispersion.as_deref() else {
            return Ok(false);
        };
        match spec.trim().to_ascii_lowercase().as_str() {
            "d3bj" | "d3(bj)" => Ok(true),
            _ => Err(format!(
                "[dft] dispersion = {spec:?} is not available for method.kind = \"{}\": a \
                 double hybrid takes \"d3bj\" (or \"d3(bj)\"), which selects its own published \
                 D3(BJ) set (B2PLYP-D3(BJ), DSD-PBEP86-D3(BJ)). A named functional would \
                 substitute another fit, and MBD@rsSCS has no double-hybrid beta.",
                self.method.kind
            )),
        }
    }

    /// What an omitted `[scf] jk`, `df_j_aux` or `df_k_aux` means for `task`:
    /// the shared rule (`ferric_scf::scf_jk::defaults`), exact four-centre J
    /// and K for every energy. An MP2-family gradient task fits its reference
    /// unless the input sets a key only the four-centre route reads.
    pub fn omitted_scf_jk(&self, task: &str) -> OmittedJk {
        let reference = if methods::entry(&self.method.kind).gradient_takes_scf_jk() {
            ReferenceClass::Mp2Gradient
        } else {
            ReferenceClass::of_functional(self.scf_functional().as_deref())
        };
        let exact_because = self
            .scf
            .exact_route_key()
            .filter(|_| reference == ReferenceClass::Mp2Gradient)
            .map(|key| format!("[scf] {key} reads the four-centre route"));
        let orbital = self.basis.name.as_deref().unwrap_or_default();
        omitted_jk(
            reference,
            crate::ri_j_task_for(task),
            orbital,
            exact_because,
        )
    }

    /// [`ScfCfg::scf_jk_choice`] for this run's kind and `task`, with
    /// [`Config::omitted_scf_jk`] for an omitted `jk`.
    pub fn scf_jk_choice(&self, task: &str) -> Result<Option<ferric_scf::scf_jk::ScfJk>, String> {
        self.scf
            .scf_jk_choice(&self.method.kind, task, &self.omitted_scf_jk(task))
    }

    /// The Kohn-Sham functional the SCF of this run uses when it is one of
    /// the SCF-only kinds: `ksdft`'s required one, and `rhf`/`uhf`/
    /// `rohf` exactly when `[dft] functional` is set -- the functional
    /// promotes the reference to RKS/UKS/ROKS. `None` for every other kind
    /// (their KS reference, if any, comes from `[rpa] xc` / `[tddft] xc` or
    /// is baked into the double hybrid).
    pub fn ks_functional(&self) -> Option<String> {
        match methods::entry(&self.method.kind).functional {
            Functional::Dft { .. } | Functional::RealTime => self.dft.functional.clone(),
            _ => None,
        }
    }

    /// The functional of the run's shared `RhfConfig` (`None`: Hartree-Fock):
    /// [`Config::ks_functional`], `[rpa] xc` for the RPA/GW kinds and `[tddft]
    /// xc` for TDA/TDDFT. `tdhf-static-polarizability` requires one: its own
    /// dispatch arm refuses an unset `[rpa] xc`.
    pub fn scf_functional(&self) -> Option<String> {
        let functional = methods::entry(&self.method.kind).functional;
        self.ks_functional().or_else(|| match functional {
            Functional::Rpa => self.rpa.xc.clone(),
            Functional::Tddft => self.tddft.xc.clone(),
            _ => None,
        })
    }

    /// The kind `run()` DISPATCHES on once the molecule is known. It differs
    /// from `method.kind` by two promotions, both of which keep the answer
    /// the config asked for:
    ///
    /// * `ksdft` on an open-shell molecule -> `"uhf"`: the UKS route
    ///   (`solve_uhf` with `RhfConfig::xc` set, and `ks_gradient_uks` for
    ///   optimize/frequencies). For ROKS use `kind = "rohf"` with `[dft]
    ///   functional`.
    /// * `rhf` with `[dft] functional` -> `"ksdft"`: RKS, identical to
    ///   `ksdft` with the same functional.
    ///
    /// `uhf`/`rohf` with a functional keep their names: the functional in
    /// `RhfConfig::xc` (from [`Config::scf_functional`]) is what
    /// makes their SCF and gradient UKS/ROKS.
    pub fn dispatch_kind(&self, multiplicity: usize) -> &str {
        match self.method.kind.as_str() {
            "ksdft" if multiplicity > 1 => "uhf",
            "rhf" if self.dft.functional.is_some() => "ksdft",
            kind => kind,
        }
    }

    /// Does this run build an integration grid the `[dft]` grid keys describe?
    /// A Kohn-Sham run does, and so does a constrained one, whose weight
    /// operator is integrated on it with or without a functional.
    fn runs_a_ks_grid(&self) -> bool {
        self.ks_grid_functional().is_some() || self.cdft.is_some()
    }

    /// The functional integrated on the run's Kohn-Sham grid, wherever its
    /// name comes from; `None` when the run builds no grid.
    fn ks_grid_functional(&self) -> Option<String> {
        match methods::entry(&self.method.kind).functional {
            Functional::HartreeFock => None,
            Functional::Dft { .. } | Functional::RealTime => self.ks_functional(),
            Functional::Rpa => self.rpa.xc.clone(),
            Functional::Tddft => self.tddft.xc.clone(),
            Functional::DoubleHybrid { name, .. } => Some(name().to_string()),
        }
    }

    /// The run's main KS grid (`RhfConfig::dft_grid`): the `[dft]` grid keys
    /// ([`DftCfg::grid_config`]) when any is set, otherwise `None`: the
    /// functional's default
    /// ([`ferric_dft::grid::AtomicGridConfig::for_functional`]). A constrained
    /// run may write the two sizes in `[cdft]` instead.
    pub fn main_dft_grid(
        &self,
        prune: Option<ferric_dft::prune::PruneScheme>,
    ) -> Result<Option<ferric_dft::grid::AtomicGridConfig>, String> {
        let xc = self.ks_grid_functional();
        match &self.cdft {
            Some(c) => crate::cdft::main_grid(c, &self.dft, prune, xc.as_deref()),
            None => self.dft.grid_config(prune, xc.as_deref()),
        }
    }

    /// Refuse a `[dft]` key that the selected `method.kind` never reads, and
    /// a missing `[dft] functional` where the kind needs one.
    ///
    /// The case that motivated it: a `[dft] functional` on a kind that runs no
    /// functional (a correlated method on an HF reference, or an RPA/TDDFT
    /// kind whose functional comes from its own section) would print a
    /// result without that functional under a config that asks for it. A
    /// plain HF number in the output looks exactly like a DFT one.
    ///
    /// On the SCF-only kinds the functional is READ: `rhf`/`uhf`/`rohf` +
    /// `[dft] functional` run RKS/UKS/ROKS (see [`Config::ks_functional`]).
    ///
    /// `[dft] dispersion` is not handled here: `run()` already refuses it for
    /// any run without a Kohn-Sham SCF, with its own message, before this
    /// runs.
    pub fn validate_dft_section(&self) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        require_functional(kind, self.dft.functional.as_deref())?;
        if let Some(f) = self.dft.functional.as_deref() {
            // The double hybrids warn when it is not their own.
            let hint = match methods::entry(kind).functional {
                Functional::Dft { .. } | Functional::RealTime | Functional::DoubleHybrid { .. } => {
                    None
                }
                Functional::Rpa => {
                    Some("this method's Kohn-Sham reference is selected by [rpa] xc".to_string())
                }
                Functional::Tddft => {
                    Some("the TDDFT functional is selected by [tddft] xc".to_string())
                }
                Functional::HartreeFock => Some(format!(
                    "kind = \"{kind}\" runs on a Hartree-Fock reference"
                )),
            };
            if let Some(hint) = hint {
                return Err(format!(
                    "[dft] functional = \"{f}\" is not used by method.kind = \"{kind}\"; the run \
                     would silently ignore it and report a result without that functional -- \
                     {hint}. Remove the key, or pick a kind that uses it."
                ));
            }
        }
        if (self.dft.lambda.is_some() || self.dft.omega.is_some()) && kind != "wb97x-l-v" {
            return Err(format!(
                "[dft] lambda / omega are the wB97X-L-V double-hybrid parameters and are only \
                 read by method.kind = \"wb97x-l-v\"; got kind = \"{kind}\", which would \
                 silently ignore them"
            ));
        }
        if self.dft.sets_grid_size() {
            // Values first (they are errors on any kind), then whether this
            // kind builds a grid for them to size at all.
            self.dft
                .grid_config(None, self.ks_grid_functional().as_deref())?;
            if !self.runs_a_ks_grid() {
                return Err(format!(
                    "[dft] grid_radial / grid_angular have no Kohn-Sham grid to size: \
                     method.kind = \"{kind}\" runs no exchange-correlation functional here, so \
                     the keys would be silently ignored"
                ));
            }
            if kind == "gw" {
                return Err("[dft] grid_radial / grid_angular are not supported with \
                            method.kind = \"gw\": the Sigma_x - v_xc correction evaluates v_xc \
                            on the DEFAULT grid, so it would not match a reference SCF run on \
                            this one"
                    .to_string());
            }
        }
        if let Some(s) = self.dft.grid_prune.as_deref() {
            // A value that parses to "no pruning" asks for nothing, so it is
            // harmless anywhere. A malformed value is left for `run()`'s
            // strict parse, which reports it first.
            let prunes = matches!(
                ferric_dft::prune::PruneScheme::parse_config_str(s),
                Ok(Some(_))
            );
            if prunes && !self.runs_a_ks_grid() {
                return Err(format!(
                    "[dft] grid_prune = \"{s}\" has no Kohn-Sham grid to prune: method.kind = \
                     \"{kind}\" runs no exchange-correlation functional here, so the key would \
                     be silently ignored"
                ));
            }
        }
        // GW's Sigma_x - v_xc correction evaluates v_xc on the default grid,
        // so ANY grid key, even one that turns pruning or the cutoff off
        // ("none", 0), would move the reference SCF off that grid.
        if kind == "gw"
            && (self.dft.grid_prune.is_some()
                || self.dft.grid_weight_cut.is_some()
                || self.dft.grid_partition.is_some())
        {
            return Err(
                "[dft] grid_prune / grid_weight_cut / grid_partition are not supported with \
                 method.kind = \"gw\": the Sigma_x - v_xc correction evaluates v_xc on the \
                 DEFAULT grid, so any other reference grid (\"none\" and 0 included) would \
                 not match it"
                    .to_string(),
            );
        }
        // Value first (an error on any kind), then whether a grid reads it.
        if self.dft.grid_partition()?.is_some() && !self.runs_a_ks_grid() {
            let p = self.dft.grid_partition.as_deref().unwrap_or_default();
            return Err(format!(
                "[dft] grid_partition = \"{p}\" has no Kohn-Sham grid to partition: \
                 method.kind = \"{kind}\" runs no exchange-correlation functional here, so \
                 the key would be silently ignored"
            ));
        }
        // Value first (an error on any kind); a cutoff of 0 asks for nothing,
        // so it is harmless anywhere.
        if let Some(cut) = self.dft.grid_weight_cut()? {
            if !self.runs_a_ks_grid() {
                return Err(format!(
                    "[dft] grid_weight_cut = {cut:e} has no Kohn-Sham grid to cut: method.kind = \
                     \"{kind}\" runs no exchange-correlation functional here, so the key would \
                     be silently ignored"
                ));
            }
            if kind == "gw" {
                return Err(
                    "[dft] grid_weight_cut is not supported with method.kind = \"gw\": \
                     the Sigma_x - v_xc correction evaluates v_xc on the DEFAULT grid, so it \
                     would not match a reference SCF run on this one"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    /// Refuse an open-shell molecule for a `method.kind`/`task` that can only
    /// build a closed-shell (RHF/RKS) reference.
    ///
    /// Two failure modes, one cause (`solve_rhf` never read the multiplicity):
    ///
    /// * an ODD electron count (measured: `ksdft` on the OH doublet, before
    ///   that kind was routed to UKS) died in the SCF with
    ///   `ScfConvergence { iterations: 0, last_energy: 0.0 }`, which reads as
    ///   a convergence problem rather than "this method is closed-shell";
    /// * an EVEN count with multiplicity > 1 SUCCEEDED as the singlet: water
    ///   with multiplicity = 3 under `rimp2` returned the singlet's RI-MP2
    ///   energy, to every digit.
    ///
    /// `solve_rhf` now refuses both itself (`ferric_scf::rhf::require_closed_shell`),
    /// which is the backstop; this check runs first so the CLI can say what
    /// IS available for the kind the user picked.
    pub fn validate_multiplicity(&self, multiplicity: usize) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if let ("laplace-sos-mp2", true, Some(form @ ("ao" | "ao-sparse" | "local"))) =
            (kind, multiplicity > 1, self.mp2.sos_formulation.as_deref())
        {
            return Err(format!(
                "[mp2] sos_formulation = \"{form}\" requires a closed-shell (restricted) \
                 reference, but the molecule has multiplicity = {multiplicity}; use \
                 sos_formulation = \"mo\" (the default) for an open-shell molecule"
            ));
        }
        if multiplicity <= 1 || open_shell_kinds(task).contains(&kind) {
            return Ok(());
        }
        let hint = match methods::entry(kind).open_shell_hint {
            Some(hint) => hint.replace("{kind}", kind).replace("{task}", task),
            None => format!("no open-shell variant of kind = \"{kind}\" is available from the CLI"),
        };
        Err(format!(
            "method.kind = \"{kind}\" (task = \"{task}\") requires a closed-shell (restricted) \
             reference, but the molecule has multiplicity = {multiplicity}; running it would \
             either fail in the SCF or silently compute the closed-shell singlet. {hint}."
        ))
    }

    /// Refuse the `[scf]` keys the open-shell SCF drivers (UHF/UKS, ROHF/ROKS)
    /// never read, when the run is open-shell: `kind = "uhf"`/`"rohf"`, or any
    /// kind on a molecule with `multiplicity > 1` (its reference is UHF).
    ///
    /// * `[scf] diis = "adiis" | "ediis"`: the open-shell solvers always run
    ///   plain Pulay DIIS (the energy-based variants exist for the closed-shell
    ///   driver only). `diis = "pulay"` is what they run, so it is admitted.
    /// * `[scf] smearing_sigma`: Fermi-Dirac smearing is closed-shell only; the
    ///   open-shell drivers keep integer occupations.
    ///
    /// A silently ignored convergence aid reads as "set, and it did not help".
    /// Honouring either is a solver change (the energy-based DIIS history and
    /// the fractional-occupation density are not one-line wire-ups there).
    pub fn validate_open_shell_scf_keys(&self, multiplicity: usize) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        if multiplicity <= 1 && methods::entry(kind).solver.is_none() {
            return Ok(());
        }
        let what = if multiplicity > 1 {
            format!("multiplicity = {multiplicity}")
        } else {
            format!("method.kind = \"{kind}\"")
        };
        if self.scf.diis_flavor()? != ferric_scf::diis::DiisFlavor::Pulay {
            return Err(format!(
                "[scf] diis = {:?} is not supported for an open-shell reference ({what}): \
                 UHF/UKS and ROHF/ROKS always run plain Pulay DIIS, so the key would be \
                 silently ignored. Remove it (or use diis = \"pulay\")",
                self.scf.diis
            ));
        }
        if self.scf.smearing_sigma.is_some() {
            return Err(format!(
                "[scf] smearing_sigma is not supported for an open-shell reference ({what}): \
                 Fermi smearing is implemented for the closed-shell solver only, so the key \
                 would be silently ignored. Remove it"
            ));
        }
        Ok(())
    }
    /// The route capability table (`ferric_core::capability::check`) on the
    /// run as configured: kind, task (`optimize` / `frequencies` need a
    /// gradient), an open-shell molecule, `[pcm]` and `[scf] relativistic`.
    /// `try_run` calls it right after [`Config::validate_multiplicity`] and
    /// the open-shell key check, before the basis is loaded, so the
    /// tailored messages of those checks (and of `validate_task_compat`)
    /// come first and this is what is left: chiefly a gradient task on a kind
    /// with no gradient outside `ENERGY_ONLY_KINDS`, which
    /// `run_optimize` / `run_frequencies` refused only after the basis and
    /// memory pool were set up. The message names every kind that runs the
    /// whole route.
    pub fn validate_route(&self, multiplicity: usize) -> Result<(), String> {
        use ferric_core::capability::{capabilities, check, Route, Task};
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if capabilities(kind).is_none() || !matches!(task, "energy" | "optimize" | "frequencies") {
            // Unknown kinds and tasks have their own messages in `try_run`.
            return Ok(());
        }
        let route = Route {
            kind,
            task: Task::from_cli(task),
            open_shell: multiplicity > 1,
            solvent: self.pcm.is_some(),
            relativistic: matches!(self.scf.relativistic_resolved(), Ok(Some(_))),
        };
        check(&route).map_err(|e| {
            if route.task.needs_gradient()
                && !ferric_core::capability::GRADIENT_KINDS.contains(&kind)
            {
                format!("method.task = \"{task}\" needs a method.kind with a nuclear gradient: {e}")
            } else {
                format!("method.kind = \"{kind}\" (task = \"{task}\"): {e}")
            }
        })
    }

    /// `[mp2] rpa_route` and its windows: their values, and that `[local]` does not ignore them.
    fn validate_full_rank_rpa(&self) -> Result<(), String> {
        self.mp2.full_rank_rpa()?;
        let named = self.mp2.rpa_route.is_some() || self.mp2.rpa_local_fit.is_some();
        if named && matches!(self.local_model(), Ok(Some(_))) {
            return Err(
                "[mp2] rpa_route and its windows choose how the full-rank dRPA is evaluated; \
                 [local] runs the amplitude solver, which reads none of them"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// `[mp2] lr_propagator` makes the long-range ring in imaginary time from the `[rpa]`
    /// frequency grid alone: `[rpa] trunc_thresh` would change the dense dRPA and nothing here.
    fn validate_local_response_rpa(&self, kind: &str) -> Result<(), String> {
        self.validate_full_rank_rpa()?;
        let truncates = self.rpa.trunc_thresh.is_some_and(|t| t > 0.0);
        if kind == "rs-mp2-rpa" && self.mp2.lr_propagator.is_some() && truncates {
            return Err(
                "[rpa] trunc_thresh truncates the dense dRPA, which [mp2] lr_propagator \
                 replaces by the local response: that response would ignore it. Remove \
                 trunc_thresh (or set it to 0), or remove lr_propagator"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Refuse a `[scf]`/`[rpa]` setting that the selected `method.task` path
    /// never reads, or reads inconsistently.
    ///
    /// * `pdep-rpa` + `task = "optimize"` + `[rpa] xc`: the RPA optimizer
    ///   (`ferric_rpa::optimize::optimize_geometry_rpa`) takes no functional
    ///   and always builds an RHF reference, so the run optimized RPA@HF and
    ///   printed "(RHF + RPA)" under a config asking for RPA@<xc> (measured:
    ///   H2/STO-3G with xc = "PBE" converged to -1.1375270338 "(RHF + RPA)").
    ///   Refused rather than warned: the result is a different method, not a
    ///   slightly different number.
    ///
    /// * `[scf] k_builder = "cosx"` + a gradient task on a kind whose
    ///   gradient does not differentiate COSX (everything except
    ///   [`COSX_GRADIENT_KINDS`]: the RI-MP2 and RPA gradients
    ///   have no COSX exchange response). Pairing COSX energies with an exact-exchange gradient
    ///   steers the optimizer to the exact-exchange stationary point while its
    ///   energies come from COSX (measured on water by central FD: -8.9e-6
    ///   Ha/Bohr at STO-3G, -1.4e-5 at cc-pVDZ). RHF/RKS, UHF/UKS and
    ///   ROHF/ROKS route through `restricted_scf_gradient` /
    ///   `unrestricted_scf_gradient` / `restricted_open_scf_gradient`, which
    ///   differentiate the COSX (and RI-J) energy the SCF built, so they are
    ///   admitted here; the library refuses the configurations those gradients
    ///   do not cover (the overlap fit with a functional, or for ROHF/ROKS)
    ///   before the SCF.
    pub fn validate_task_compat(&self) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if matches!(kind, "rpa" | "pdep-rpa") && is_gradient_task(task) {
            if let Some(xc) = self.rpa.xc.as_deref() {
                return Err(format!(
                    "[rpa] xc = \"{xc}\" is not supported with method.kind = \"{kind}\", \
                     task = \"{task}\": the RPA gradient always differentiates an RHF \
                     reference (RPA@HF), so the functional would be silently ignored. Remove \
                     [rpa] xc to optimize on the RPA@HF surface, or use task = \"energy\" for \
                     RPA@{xc}."
                ));
            }
        }
        // The TDHF static polarizability is wired and checked on a Kohn-Sham
        // reference only. The arm refused a missing `[rpa] xc` too, but only
        // after the (HF) reference SCF had run.
        if kind == "tdhf-static-polarizability" && self.rpa.xc.is_none() {
            return Err(
                "method.kind = \"tdhf-static-polarizability\" requires [rpa] xc \
                 (e.g. xc = \"PBE\") -- this path is only wired and checked for a \
                 Kohn-Sham reference"
                    .to_string(),
            );
        }
        if task != "energy" && ENERGY_ONLY_KINDS.contains(&kind) {
            return Err(format!(
                "method.kind = \"{kind}\" supports task = \"energy\" only (got \"{task}\" with \
                 multiplicity = {}): it has no nuclear gradient, for closed or open shells, and \
                 optimize/frequencies are built from analytic gradients. Use task = \"energy\".",
                self.molecule.multiplicity
            ));
        }
        self.validate_cli_wired_keys()?;
        if task != "energy" && self.scf.k_builder_is_cosx() && !COSX_GRADIENT_KINDS.contains(&kind)
        {
            return Err(format!(
                "[scf] k_builder = \"cosx\" is not supported with method.kind = \"{kind}\", \
                 task = \"{task}\": this method's gradient is built from exact exchange, so it would not be the derivative of the COSX energy. \
                 COSX gradients exist for kind = \"rhf\" / \"uhf\" / \"rohf\" / \"ksdft\"; \
                 use k_builder = \"direct\" or \"link\" here, or task = \"energy\"."
            ));
        }
        // Last, so a refusal above that says more comes first.
        key_table::check(self)
    }
}

impl Config {
    /// The typed `[gpu]` + `[precision]` request (call after
    /// `validate_loaded_values`; a malformed `[precision]` key reads as unset
    /// here). The `--gpu` flag is added by the caller.
    pub fn gpu_explicit(&self) -> ferric_core::gpu::GpuSettingsExplicit {
        ferric_core::gpu::GpuSettingsExplicit {
            precision_section: self.precision.typed().unwrap_or_default(),
            ..self.gpu.explicit()
        }
    }

    /// Value checks on `[external_potential]` smeared-charge widths and the
    /// `[pcm]` section, run by [`load_config`] so a bad value fails at load
    /// time on every entry point.
    /// `dfj-f32` in `[precision] mixed_kernels` names the f32 RI-J tensor
    /// (`ferric_scf::df_j::resolve_ri_j_precision`); naming it next to
    /// `ri_j_precision = "f64"` asks for both precisions and is refused.
    fn check_ri_j_precision_against_mixed_kernels(&self) -> Result<(), String> {
        let gpu_kernels = match &self.gpu {
            GpuSection::Table(t) => t.mixed_kernels.as_ref(),
            GpuSection::Preset(_) => None,
        };
        let names_dfj_f32 = self
            .precision
            .mixed_kernels
            .iter()
            .chain(gpu_kernels)
            .flatten()
            .any(|k| k.trim() == ferric_core::gpu::MixedKernel::DfjF32.name());
        if names_dfj_f32
            && self.scf.ri_j_precision_resolved()? == Some(ferric_scf::df_j::RiJPrecision::F64)
        {
            return Err(
                "[scf] ri_j_precision = \"f64\" contradicts \"dfj-f32\" in mixed_kernels \
                 (which asks for the f32 RI-J tensor); drop one of them"
                    .into(),
            );
        }
        Ok(())
    }
    /// Every post-parse value check `load_config` runs, in order: memory,
    /// SCF, `[mp2] linlccd_variant` and the `[local]` values, then the
    /// CLI-wired keys.
    fn validate_loaded_values(&self) -> Result<(), String> {
        self.validate_md()?;
        crate::geom_resume::validate(self)?;
        self.memory.validate()?;
        self.parallel.validate()?;
        self.gpu.validate()?;
        self.precision.validate()?;
        self.gpu_explicit().check_precision_aliases()?;
        self.scf.validate()?;
        self.check_ri_j_precision_against_mixed_kernels()?;
        self.validate_guess_basis_keys()?;
        self.mp2.linlccd_variant()?;
        self.mp2.linlccd_integrals()?;
        self.cc_ladder()?;
        self.cc_fno()?;
        self.local_model()?;
        self.external_potential.validate()?;
        match &self.pcm {
            Some(pcm) => pcm.to_pcm_config().map(|_| ()),
            None => Ok(()),
        }
    }

    /// What `[local]` on `method.kind = "rs-mp2-rpa"` does not support, each
    /// refused by the key that asks for it: more than one point, the smaller
    /// fitting set of the long range, a canonical reference, and with the
    /// per-range masks (`ferric_rpa::rs_mp2_rpa_local`) the terf split (the
    /// signed long-range factor has no path under masking), so `attenuator`,
    /// `r0`, `r0_sweep` and `terf_omega`. The matched subtraction
    /// (`ferric_rpa::rs_mp2_rpa_matched`) takes the terf split, and refuses
    /// formulation `"mixed-rings"` and `rings = "all"`. `integral_direct`,
    /// `virtual_space` and `eps_sweep` are refused by the shared rules above
    /// and below; open shell by the closed-shell rule at the end of
    /// [`Config::validate_local`].
    fn validate_local_rs_mp2_rpa(&self, model: &LocalModel) -> Result<(), String> {
        let m = &self.mp2;
        let terf_keys = [
            (
                m.attenuator.as_deref().is_some_and(|a| a != "erf"),
                "attenuator",
            ),
            (m.r0.is_some(), "r0"),
            (m.r0_sweep.is_some(), "r0_sweep"),
            (m.terf_omega.is_some(), "terf_omega"),
        ];
        // One point, one formulation: the local route is a single-point
        // approximation, compared against the RI scan point by point.
        let scan_keys = [
            (m.omega_scan.is_some(), "omega_scan"),
            (m.formulations.is_some(), "formulations"),
        ];
        if let Some((_, key)) = scan_keys.iter().find(|(set, _)| *set) {
            return Err(format!(
                "[local] with method.kind = \"rs-mp2-rpa\" runs one omega and one \
                 formulation: [mp2] {key} is not supported under [local]. Run the points as \
                 separate inputs, or remove [local] to scan exactly"
            ));
        }
        if m.lr_aux_threshold.is_some() {
            return Err(
                "[mp2] lr_aux_threshold (and lr_local_fit, lr_propagator) is not read \
                 under [local], which fits every range in the full set: remove one of the two"
                    .to_string(),
            );
        }
        if model.matched.is_some() {
            m.validate_matched_subtraction()?;
        } else if let Some((_, key)) = terf_keys.iter().find(|(set, _)| *set) {
            return Err(format!(
                "[local] with method.kind = \"rs-mp2-rpa\" supports the erf split only: \
                 [mp2] {key} selects the terf split, whose long-range factor is the signed \
                 [B_C; B_terfc] and has no path under the amplitude mask. Remove [mp2] {key} \
                 (erf), set [local] subtraction = \"matched\", or remove [local] to run terf \
                 exactly"
            ));
        }
        if model.reference {
            return Err(
                "[local] reference = true is not supported with method.kind = \"rs-mp2-rpa\": \
                 there is no canonical reference inside the local run; compare with the same \
                 input without [local] (the RI scan), which is the eps -> 0 limit"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// The integral-direct-specific `[local]` rules: the kind, and the
    /// validated terfc parameter box of the Schwarz cut (the angular-momentum
    /// limit needs the molecule's basis and is reported when the run starts).
    fn validate_local_direct(&self, kind: &str, model: &LocalModel) -> Result<(), String> {
        // the local OP-MP3 shares the local MP2 maps, but has no integral-direct path
        let maps_kind = matches!(kind, "rimp2" | "att-rimp2" | "opmp3");
        if kind != "rimp2" && kind != "att-rimp2" {
            if let Some(l) = self.local.as_ref() {
                // The kinds a key applies to: the local MP2, or also the
                // local OP-MP3 on the MP2 maps.
                const MP2: &str = "\"rimp2\" or \"att-rimp2\"";
                const MAPS: &str = "\"rimp2\", \"att-rimp2\" or \"opmp3\"";
                // (key set?, key, what it selects, what the other kinds do
                // instead, the kinds it applies to)
                let mp2_only: [(bool, &str, &str, &str, &str); 4] = [
                    (
                        l.integral_direct.is_some(),
                        "integral_direct",
                        "is the integral-direct local MP2",
                        "",
                        MP2,
                    ),
                    (
                        // rs-mp2-rpa's local MP2 ranges run the same PCG
                        l.cg_energy_target.is_some() && kind != "rs-mp2-rpa",
                        "cg_energy_target",
                        "sets the energy-error stop of the local-MP2 amplitude solve",
                        ", which solves to its own tolerance",
                        MP2,
                    ),
                    (
                        l.mask_certificate.is_some(),
                        "mask_certificate",
                        "is the Hylleraas mask certificate of the local MP2",
                        "",
                        MP2,
                    ),
                    (
                        l.virtual_space.is_some() && !maps_kind,
                        "virtual_space",
                        "selects the VV-HV build of the local MP2",
                        ", which always uses the dense build",
                        MAPS,
                    ),
                ];
                if let Some((_, key, what, instead, kinds)) = mp2_only.iter().find(|r| r.0) {
                    return Err(format!(
                        "[local] {key} {what} and applies to method.kind = {kinds} only (got \
                         \"{kind}\"{instead})"
                    ));
                }
            }
        }
        if kind == "att-rimp2"
            && model.direct.as_ref().is_some_and(|d| d.schwarz_skip > 0.0)
            && self.mp2.att_rimp2_op()? == AttRimp2Op::Terfc
        {
            // A basis given by `path` has no registry name; the table default
            // is not consulted there, so the check runs when r0 is explicit.
            let basis = self.basis.name.as_deref().unwrap_or("");
            if self.mp2.att_r0.is_some() || !basis.is_empty() {
                ferric_integrals::schwarz::check_terfc_parameters_validated(
                    self.mp2.att_rimp2_operator(basis)?,
                )
                .map_err(|e| format!("[local] integral_direct: {e}"))?;
            }
        }
        Ok(())
    }

    /// The `[cc] ladder` route for closed-shell CCSD (`Auto` when the
    /// section or key is absent).
    pub fn cc_ladder(&self) -> Result<ferric_cc::CcsdLadder, String> {
        self.cc
            .as_ref()
            .map_or(Ok(ferric_cc::CcsdLadder::Auto), CcCfg::ladder)
    }

    /// The `[cc] fno_threshold` / `fno_retained` criterion (`None` when the
    /// section or keys are absent).
    pub fn cc_fno(&self) -> Result<Option<ferric_cc::fno::FnoCriterion>, String> {
        self.cc.as_ref().map_or(Ok(None), CcCfg::fno)
    }

    /// `[eom]` is read by `eom-ccsd` only, and its values are checked here.
    fn validate_eom_section(&self, kind: &str) -> Result<(), String> {
        let Some(eom) = &self.eom else {
            return Ok(());
        };
        if kind != "eom-ccsd" {
            return Err(format!(
                "[eom] is read by method.kind = \"eom-ccsd\" only; kind = \"{kind}\" would \
                 silently ignore it"
            ));
        }
        eom.to_config(None).map(|_| ())
    }

    /// The `[eom]` solver config (defaults when the section is absent).
    pub fn eom_config(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_cc::eom_ccsd::EomCcsdConfig, String> {
        self.eom
            .clone()
            .unwrap_or_default()
            .to_config(memory_budget_bytes)
    }

    /// `[adc2]` is read by `adc2` only, and its values are checked here.
    fn validate_adc2_section(&self, kind: &str) -> Result<(), String> {
        let Some(adc2) = &self.adc2 else {
            return Ok(());
        };
        if kind != "adc2" {
            return Err(format!(
                "[adc2] is read by method.kind = \"adc2\" only; kind = \"{kind}\" would \
                 silently ignore it"
            ));
        }
        adc2.to_config(None).map(|_| ())
    }

    /// The `[adc2]` solver config (defaults when the section is absent).
    pub fn adc2_config(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_cc::adc2::Adc2Config, String> {
        self.adc2
            .clone()
            .unwrap_or_default()
            .to_config(memory_budget_bytes)
    }

    /// `[cc]` is read by the closed-shell CCSD kinds only. An open shell
    /// admits the section when it says no more than `ladder = "auto"`, the
    /// default.
    fn validate_cc_section(&self, kind: &str, mult: usize) -> Result<(), String> {
        let Some(cc) = &self.cc else {
            return Ok(());
        };
        if !matches!(kind, "ccsd" | "ccsd(t)" | "eom-ccsd") {
            return Err(format!(
                "[cc] is read by method.kind = \"ccsd\", \"ccsd(t)\" and \"eom-ccsd\" only; \
                 kind = \"{kind}\" would silently ignore it"
            ));
        }
        if kind == "eom-ccsd" && self.cc_fno()?.is_some() {
            return Err(
                "[cc] fno_threshold / fno_retained are read by kind = \"ccsd\" and \"ccsd(t)\" only: the \
                 ΔMP2 correction restores a ground-state correlation energy and says nothing \
                 about an excitation energy"
                    .into(),
            );
        }
        let default_only = cc.ladder.as_deref().is_none_or(|l| l == "auto")
            && cc.fno_threshold.is_none()
            && cc.fno_retained.is_none();
        if mult > 1 && !default_only {
            return Err(format!(
                "[cc] applies to closed-shell CCSD only; multiplicity = {mult} would take an \
                 open-shell route with no ladder choice"
            ));
        }
        Ok(())
    }

    /// `[scf] guess_basis` / `guess_projection`: strict parse, and refused
    /// for a periodic `[cell]` system (the secondary-basis guess is molecular).
    fn validate_guess_basis_keys(&self) -> Result<(), String> {
        self.scf.guess_basis_config()?;
        if self.scf.guess_basis.is_none() {
            return Ok(());
        }
        if self.cell.is_some() {
            return Err(
                "[scf] guess_basis is not supported for a periodic [cell] system: \
                        the secondary-basis guess is molecular only"
                    .into(),
            );
        }
        Ok(())
    }

    /// Kind/task/value checks for the keys that wire Python-only library
    /// capabilities into the CLI: `[pcm]`, `[scf] stability_descent`,
    /// `[dft] grid_radial`/`grid_angular` (task side; the kind side is in
    /// [`Config::validate_dft_section`]), `[mp2] oo_*`, `[mp2] terf_omega`,
    /// `[mp2] attenuator`/`r0` on `att-rimp2`, and `[gw] reference`.
    ///
    /// Every refusal is a key the selected kind/task would otherwise read
    /// wrongly or not at all. Pure function of the config: the multiplicity
    /// is `[molecule] multiplicity`, which is what the solved molecule
    /// carries (with `[qmmm]` too — the QM region takes it).
    /// `[scf] relativistic`: energies only, for [`X2C_KINDS`], molecules only.
    fn validate_relativistic(&self) -> Result<(), String> {
        let Some(rel) = self.scf.relativistic_resolved()? else {
            return Ok(());
        };
        let (kind, task) = (self.method.kind.as_str(), self.method.task.as_str());
        let name = rel.as_str();
        if task != "energy" {
            return Err(format!(
                "[scf] relativistic = \"{name}\" is not supported with method.task = \"{task}\": \
                 the X2C-1e core Hamiltonian has no analytic nuclear derivative, so a gradient \
                 or Hessian would belong to the nonrelativistic surface. Use task = \"energy\"."
            ));
        }
        if self.cell.is_some() {
            return Err(format!(
                "[scf] relativistic = \"{name}\" is not available with [cell]: X2C-1e is built \
                 for a molecule's nuclear potential only"
            ));
        }
        if !X2C_KINDS.contains(&kind) {
            return Err(format!(
                "[scf] relativistic = \"{name}\" is wired for method.kind = {} only; kind = \
                 \"{kind}\" either rebuilds the nonrelativistic core Hamiltonian from the \
                 reference or has not been checked against an X2C reference. Remove \
                 relativistic, or use one of those kinds.",
                X2C_KINDS.join(", ")
            ));
        }
        Ok(())
    }

    /// `[pcm]`: its own keys, no `[cosmo]` beside it, and the kinds and tasks
    /// whose solvent treatment is wired.
    fn validate_pcm(&self, kind: &str, task: &str) -> Result<(), String> {
        if let Some(pcm) = &self.pcm {
            pcm.to_pcm_config()?;
            if self.cosmo.is_some() {
                return Err(
                    "[pcm] and [cosmo] are both set: they are two models of the same \
                            solvent and would be ADDED, solvating the molecule twice. Keep one."
                        .to_string(),
                );
            }
            let optimize_ok = task == "optimize" && PCM_OPTIMIZE_KINDS.contains(&kind);
            if task != "energy" && !optimize_ok {
                return Err(format!(
                    "[pcm] is not supported with method.task = \"{task}\" for kind = \
                     \"{kind}\": the IEF-PCM gradient term is wired into task = \"optimize\" \
                     for kind = {} only, so this run would mix a vacuum gradient/Hessian with \
                     solvated energies. Use task = \"energy\".",
                    PCM_OPTIMIZE_KINDS.join(", ")
                ));
            }
            if !PCM_KINDS.contains(&kind) {
                return Err(format!(
                    "[pcm] is wired for method.kind = {} only; kind = \"{kind}\" would run \
                     its method on a solvated reference whose solvent treatment has not been \
                     validated for it. Remove [pcm], or use one of those kinds.",
                    PCM_KINDS.join(", ")
                ));
            }
            if kind == "pdep-rpa" && self.rpa.export_npz.is_some() {
                return Err(
                    "[pcm] with [rpa] export_npz is not supported: the NPZ property \
                            paths re-run free-atom and property SCFs from the same SCF \
                            config, which would put isolated atoms in the solvent cavity. \
                            Run the export without [pcm]."
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    /// `[scf] stability_max_iter` / `stability_max_subspace` only where a
    /// stability eigensolve runs: a limit of a solve that never happens is an
    /// error, not ignored.
    fn validate_stability_limits(&self) -> Result<(), String> {
        let s = &self.scf;
        let key = match (s.stability_max_iter, s.stability_max_subspace) {
            (Some(_), _) => "stability_max_iter",
            (None, Some(_)) => "stability_max_subspace",
            (None, None) => return Ok(()),
        };
        let cdft_descends = |c: &crate::cdft::CdftCfg| c.stability_descent != Some(false);
        if s.runs_stability_check() || self.cdft.as_ref().is_some_and(cdft_descends) {
            return Ok(());
        }
        Err(format!(
            "[scf] {key} limits the stability eigensolve, which this run does not do; set \
             check_stability = true or stability_descent = true, or remove it"
        ))
    }

    /// `[scf] stability_descent`: task = "energy" on a descent-capable SCF only.
    fn validate_stability_descent(&self, kind: &str, task: &str) -> Result<(), String> {
        if self.scf.stability_descent {
            if task != "energy" {
                return Err(format!(
                    "[scf] stability_descent is supported for task = \"energy\" only (got \
                     \"{task}\"): a descent can switch the electronic state between geometry \
                     steps, so the surface being followed would not be one surface."
                ));
            }
            let m = methods::entry(kind);
            if !m.is_rhf_or_uhf_solver() {
                let why = if m.is_scf() {
                    "ROHF/ROKS has no implemented orbital Hessian (the Roothaan \
                     open-shell Hessian is a third operator), so there is no \
                     descent to follow"
                        .to_string()
                } else {
                    format!("kind = \"{kind}\" does not run the descent-capable SCF")
                };
                return Err(format!(
                    "[scf] stability_descent is honoured by kind = \"rhf\", \"uhf\" and \
                     \"ksdft\" only: {why}."
                ));
            }
        }
        Ok(())
    }

    /// `[scf] save_reference` / `read_reference` / `reference_file` /
    /// `read_reference_other_build` (combinations: `ReferenceKeys::validate`):
    /// only the runs whose reference SCF is the shared one in `try_run` (the
    /// correlated kinds, `task = "energy"`) save or read it. Everything else
    /// solves its SCF elsewhere (its own driver, a convergence ladder, one SCF
    /// per geometry), so the key would be silently ignored there.
    pub fn validate_reference_io(&self) -> Result<(), String> {
        let s = &self.scf;
        let keys = s.reference_keys();
        keys.validate(crate::reference_io::Surface::Cli)?;
        let Some(key) = keys.key() else {
            return Ok(());
        };
        let task = self.method.task.as_str();
        if task != "energy" {
            return Err(format!(
                "[scf] {key} is supported for task = \"energy\" only (got \"{task}\"): \
                 an optimization or a Hessian solves a new SCF at every geometry"
            ));
        }
        if self.periodic.is_some() || self.cell.is_some() {
            return Err(format!(
                "[scf] {key} is not supported with [cell]: the periodic SCF is not checkpointed"
            ));
        }
        let kind = self.dispatch_kind(self.molecule.multiplicity);
        let m = methods::entry(kind);
        let why = if m.is_scf() {
            Some(
                "an SCF kind converges through its own route (the rhf/ksdft convergence \
                 ladder, or the UHF/ROHF driver), which the correlated kinds do not take, \
                 so its reference would be refused by every correlated run; save the \
                 reference from the first correlated run instead",
            )
        } else if m.is_double_hybrid() {
            Some("a double hybrid converges its own Kohn-Sham reference")
        } else if m.keys.is_none() {
            Some("this kind runs its own reference SCF")
        } else {
            None
        };
        if let Some(why) = why {
            return Err(format!(
                "[scf] {key} is supported by the correlated kinds (rimp2, ccsd, drpa, gw, \
                 ...) only, not kind = \"{kind}\": {why}"
            ));
        }
        if keys.may_read() {
            for (set, name) in [
                (s.check_stability, "check_stability"),
                (s.stability_descent, "stability_descent"),
            ] {
                if set {
                    return Err(format!(
                        "[scf] {key} cannot be combined with {name}: the stability \
                         analysis is not stored with the reference, so a run that reads it \
                         would report it as not run"
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn validate_cli_wired_keys(&self) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        let mult = self.molecule.multiplicity;
        self.scf_jk_choice(task)?;

        if self.cosmo.is_some() && task != "energy" {
            return Err(format!(
                "[cosmo] is not supported with method.task = \"{task}\": COSMO has no \
                 analytic gradient, so this run would follow the vacuum-form gradient of a \
                 solvated energy. Use [pcm] (IEF-PCM, which has one; task = \"optimize\"), \
                 or task = \"energy\" with [cosmo]."
            ));
        }

        // A solvated reference under linear response needs the solvent's own
        // response term; it is built for IEF-PCM (`[pcm]`), not for COSMO.
        // Fixed charges (`[external_potential]`, `[qmmm]`) need none.
        let td = methods::entry(kind).is_tddft();
        if self.cosmo.is_some() && td {
            return Err(format!(
                "[cosmo] is not supported with method.kind = \"{kind}\": the roots would come \
                 from a solvated reference with no solvent response term in the linear-response \
                 matrices. Use [pcm] (IEF-PCM, with its response term); fixed charges in \
                 [external_potential] or [qmmm] are supported too."
            ));
        }
        if self.pcm.as_ref().is_some_and(|p| p.eps_optical.is_some()) && !td {
            return Err(format!(
                "[pcm] eps_optical is the optical dielectric of the TDDFT response and is read \
                 by kind = \"tda\" / \"tddft\" only; kind = \"{kind}\" would ignore it. Remove it."
            ));
        }
        if self.tddft.pcm_solvation.is_some() && !(td && self.pcm.is_some()) {
            return Err(
                "[tddft] pcm_solvation needs [pcm] and kind = \"tda\" or \"tddft\"".to_string(),
            );
        }
        if td {
            if let Some(p) = &self.pcm {
                self.tddft_pcm(p.to_pcm_config()?)?;
            }
        }

        self.validate_pcm(kind, task)?;

        self.validate_relativistic()?;
        self.validate_polarizable_embedding()?;
        crate::cdft::validate(self)?;
        self.scf.validate_accelerators(kind, mult)?;
        self.validate_symmetry_keys()?;

        self.validate_stability_descent(kind, task)?;
        self.validate_stability_limits()?;
        self.validate_reference_io()?;

        if self.mp2.sets_oo_keys() {
            if kind != "oo-rimp2" {
                return Err(format!(
                    "[mp2] oo_max_iter / oo_grad_conv / oo_level_shift / oo_diis_size are \
                     read by method.kind = \"oo-rimp2\" only; kind = \"{kind}\" would \
                     silently ignore them"
                ));
            }
            self.mp2.validate_oo_keys()?;
        }

        if kind == "rs-mp2-rpa" {
            self.local_model()?;
            key_table::check_section(self, "rpa")?;
        }
        self.mp2.validate_rs_scan_keys(kind)?;
        self.mp2.validate_rs_rings(kind)?;
        self.mp2.validate_lr_aux(kind)?;
        self.validate_local_response_rpa(kind)?;

        if let Some(w) = self.mp2.terf_omega {
            if kind != "rs-mp2-rpa" || self.mp2.attenuator.as_deref() != Some("terf") {
                return Err(format!(
                    "[mp2] terf_omega is read by method.kind = \"rs-mp2-rpa\" with \
                     attenuator = \"terf\" only (got kind = \"{kind}\", attenuator = {:?}); \
                     it would be silently ignored",
                    self.mp2.attenuator
                ));
            }
            if !(w.is_finite() && w > 0.0) {
                return Err(format!(
                    "[mp2] terf_omega must be finite and > 0 (Å⁻¹), got {w}"
                ));
            }
        }

        if kind == "att-rimp2" {
            self.mp2.att_rimp2_op()?;
        } else if self.mp2.att_operator.is_some()
            || self.mp2.att_r0.is_some()
            || self.mp2.att_omega.is_some()
        {
            let hint = if kind == "rs-mp2-rpa" {
                " (rs-mp2-rpa's range split is attenuator = \"erf\" | \"terf\" with r0)"
            } else {
                ""
            };
            return Err(format!(
                "[mp2] att_operator / att_r0 / att_omega are read by method.kind = \"att-rimp2\" only; \
                 kind = \"{kind}\" would silently ignore them{hint}"
            ));
        }

        self.validate_local()?;
        self.validate_ri(kind, mult)?;
        crate::f12::validate(self, kind, mult)?;
        self.validate_cc_section(kind, mult)?;
        self.validate_eom_section(kind)?;
        self.validate_adc2_section(kind)?;

        if self.mp2.reference.is_some() {
            self.mp2.parse_reference()?;
            if kind != "rimp2" || self.method.task != "energy" {
                return Err(format!(
                    "[mp2] reference is read by method.kind = \"rimp2\" with task = \"energy\" \
                     only; kind = \"{kind}\" with task = \"{}\" runs its open shells on a UHF \
                     reference and would silently ignore it",
                    self.method.task
                ));
            }
            if mult <= 1 {
                return Err(
                    "[mp2] reference applies to an open-shell molecule (multiplicity > 1); a \
                     closed-shell rimp2 runs on an RHF reference, so the key would be silently \
                     ignored"
                        .to_string(),
                );
            }
        }

        if self.gw.reference.is_some() {
            self.gw.parse_reference()?;
            if kind != "gw" {
                return Err(format!(
                    "[gw] reference is read by method.kind = \"gw\" only; kind = \"{kind}\" \
                     would silently ignore it"
                ));
            }
            if mult <= 1 {
                return Err(
                    "[gw] reference applies to an open-shell molecule (multiplicity > \
                            1); a closed-shell gw runs on an RHF/RKS reference, so the key \
                            would be silently ignored"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

impl Config {
    /// The local model of this run: `Ok(None)` when the method is computed
    /// exactly (no `[local]`, or `scheme = "none"`), else the resolved
    /// amplitude-threshold model. Value rules only; the kind rules are
    /// [`Config::validate_local`]'s.
    pub fn local_model(&self) -> Result<Option<LocalModel>, String> {
        match &self.local {
            None => Ok(None),
            Some(l) => l.model(),
        }
    }

    /// The kind/task rules of `[qmmm] polarizabilities_angstrom3` / `thole_a`.
    ///
    /// The induced dipoles enter the SCF energy and the SCF Fock matrix only.
    /// Nothing else differentiates or consumes them: the CLI's geometry and
    /// frequency tasks use the plain gradient, and a correlated method treats
    /// the polarized SCF as an ordinary reference. Each of those would report
    /// a number that silently omits the polarization, so they are refused.
    /// ROHF/ROKS runs the shared SCF code but has no polarizable test.
    pub fn validate_polarizable_embedding(&self) -> Result<(), String> {
        let Some(q) = self.qmmm.as_ref() else {
            return Ok(());
        };
        if q.polarizabilities_angstrom3.is_empty() {
            return match (q.thole_a, &q.polarization_exclusions) {
                (Some(_), _) => Err("[qmmm] thole_a needs polarizabilities_angstrom3: with no \
                                     polarizable site it would be silently ignored"
                    .to_string()),
                (_, Some(_)) => Err("[qmmm] polarization_exclusions needs \
                                     polarizabilities_angstrom3: with no polarizable site it \
                                     would be silently ignored"
                    .to_string()),
                _ => Ok(()),
            };
        }
        if let Some(e) = &q.polarization_exclusions {
            ferric_scf::qmmm::PolarizationExclusions::parse_config_str(e)
                .map_err(|err| format!("[qmmm] {err}"))?;
        }
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if task != "energy" {
            return Err(format!(
                "[qmmm] polarizabilities_angstrom3 is supported for method.task = \"energy\" \
                 only (got \"{task}\"): the CLI's optimizers and frequency runs use the \
                 non-polarizable gradient, so they would follow a different surface than the \
                 polarized energy. Python run_qmmm carries the polarizable gradient."
            ));
        }
        if !methods::entry(kind).is_rhf_or_uhf_solver() {
            return Err(format!(
                "[qmmm] polarizabilities_angstrom3 is wired for method.kind = \"rhf\", \
                 \"uhf\" and \"ksdft\" (with [dft] functional for KS) only; kind = \"{kind}\" \
                 would not carry the induced-dipole terms through its method."
            ));
        }
        if self.cosmo.is_some() || self.pcm.is_some() {
            return Err(
                "[qmmm] polarizabilities_angstrom3 with [cosmo] or [pcm] is not supported: the \
                 combination of a polarizable embedding and an implicit solvent has not been \
                 validated"
                    .to_string(),
            );
        }
        if self.scf.relativistic.is_some() {
            return Err(
                "[qmmm] polarizabilities_angstrom3 with [scf] relativistic is not supported: \
                 the polarizable embedding has been validated on the nonrelativistic core \
                 Hamiltonian only"
                    .to_string(),
            );
        }
        if let Some(a) = q.thole_a {
            if !(a.is_finite() && a >= 0.0) {
                return Err(format!(
                    "[qmmm] thole_a must be finite and >= 0 (0.0 disables damping), got {a}"
                ));
            }
        }
        Ok(())
    }

    /// The fit selected by `[ri]` (`Coulomb` when the section is absent).
    pub fn ri_fit(&self) -> Result<ferric_mo::omega_ri::RiFit, String> {
        match &self.ri {
            None => Ok(ferric_mo::omega_ri::RiFit::Coulomb),
            Some(r) => r.fit(),
        }
    }

    /// Whether `laplace-mp2` / `laplace-sos-mp2` take the omega-RI-CDD route:
    /// a non-Coulomb `[ri]` fit or any `[mp2] cdd_*` key selects it (an
    /// `[ri]` section that names the Coulomb fit leaves the plain path).
    pub fn uses_cdd_route(&self) -> bool {
        self.ri_fit().map(|f| !f.is_coulomb()).unwrap_or(false)
            || self.mp2.cdd_tol.is_some()
            || self.mp2.cdd_schwarz_thresh.is_some()
            || self.mp2.cdd_pair_thresh.is_some()
    }

    /// The rules of `[ri]` and `[mp2] cdd_*`. Each refusal is a key a run
    /// would otherwise silently ignore, or a combination no code path
    /// implements: `[ri]` on a kind without a fit choice; and, for the erfc fit,
    /// `task != "energy"` (no omega-RI gradient), a local `[local]` scheme,
    /// open-shell `rimp2` /
    /// `laplace-*` (closed-shell drivers only), or on `pdep-rpa` with an NPZ
    /// / eigenpotential export (the property paths build their own Coulomb
    /// fit); `cdd_*` on any kind but `laplace-mp2` / `laplace-sos-mp2`; the
    /// exchange screens on `laplace-sos-mp2`; and `sos_formulation` /
    /// `domain_cutoff_bohr` on the CDD route.
    pub fn validate_ri(&self, kind: &str, mult: usize) -> Result<(), String> {
        let lap = matches!(kind, "laplace-mp2" | "laplace-sos-mp2");
        let cdd_keys: Vec<&str> = [
            ("cdd_tol", self.mp2.cdd_tol),
            ("cdd_schwarz_thresh", self.mp2.cdd_schwarz_thresh),
            ("cdd_pair_thresh", self.mp2.cdd_pair_thresh),
        ]
        .into_iter()
        .filter_map(|(k, v)| v.map(|_| k))
        .collect();
        if !cdd_keys.is_empty() && !lap {
            return Err(format!(
                "[mp2] {} {} read by method.kind = \"laplace-mp2\" / \"laplace-sos-mp2\" \
                 only; kind = \"{kind}\" would silently ignore it",
                cdd_keys.join(", "),
                if cdd_keys.len() == 1 { "is" } else { "are" }
            ));
        }
        for (k, v) in [
            ("cdd_tol", self.mp2.cdd_tol),
            ("cdd_schwarz_thresh", self.mp2.cdd_schwarz_thresh),
            ("cdd_pair_thresh", self.mp2.cdd_pair_thresh),
        ] {
            if let Some(x) = v {
                if !(x.is_finite() && x >= 0.0) {
                    return Err(format!("[mp2] {k} must be finite and >= 0 (got {x})"));
                }
            }
        }
        if kind == "laplace-sos-mp2"
            && (self.mp2.cdd_schwarz_thresh.is_some() || self.mp2.cdd_pair_thresh.is_some())
        {
            return Err(
                "[mp2] cdd_schwarz_thresh / cdd_pair_thresh screen the exchange term, which \
                 SOS-MP2 does not have; remove them for laplace-sos-mp2"
                    .to_string(),
            );
        }
        if lap && self.uses_cdd_route() {
            if self.mp2.sos_formulation.is_some() || self.mp2.domain_cutoff_bohr.is_some() {
                return Err(
                    "[mp2] sos_formulation / domain_cutoff_bohr select the plain Laplace \
                     SOS-MP2 algebra; the omega-RI-CDD route ([ri] or [mp2] cdd_*) has its \
                     own. Remove one or the other."
                        .to_string(),
                );
            }
            if mult != 1 {
                return Err(format!(
                    "the omega-RI-CDD route of {kind} is closed-shell only (multiplicity = {mult})"
                ));
            }
        }
        let Some(ri) = &self.ri else {
            return Ok(());
        };
        if !methods::entry(kind).ri {
            return Err(format!(
                "[ri] applies to method.kind = {} only; kind = \"{kind}\" would silently \
                 ignore it. Remove [ri].",
                methods::quoted(|m| m.ri)
            ));
        }
        if ri.fit()?.is_coulomb() {
            // The Coulomb fit is what every path computes without [ri].
            return Ok(());
        }
        if self.method.task != "energy" {
            return Err(format!(
                "[ri] is energy-only: there is no omega-RI gradient (task = \"{}\")",
                self.method.task
            ));
        }
        if matches!(self.local_model(), Ok(Some(_))) {
            return Err(
                "[ri] metric = \"erfc\" and a local [local] scheme cannot be combined: the local correlation paths build \
                 their own Coulomb-metric fits"
                    .to_string(),
            );
        }
        if kind == "rimp2" && mult != 1 {
            return Err(format!(
                "[ri] on rimp2 is closed-shell only (multiplicity = {mult}); the open-shell \
                 RI-MP2 has no omega-RI fit"
            ));
        }
        if kind == "pdep-rpa"
            && (self.rpa.export_npz.is_some() || self.rpa.export_eigpot_prefix.is_some())
        {
            return Err(
                "[ri] on pdep-rpa is energy-only: the NPZ / eigenpotential property exports \
                 build their own Coulomb-metric fit. Remove [rpa] export_npz / \
                 export_eigpot_prefix or [ri]."
                    .to_string(),
            );
        }
        Ok(())
    }

    /// The `[mp2]` LinLCCD keys are read by `kind = "linlccd"` only, and its
    /// exact-integral route has no `[local]` form. Returns whether this run
    /// is the exact-integral LinLCCD.
    fn linlccd_key_scope(&self, kind: &str, local: bool) -> Result<bool, String> {
        for (key, set) in [
            ("linlccd_variant", self.mp2.linlccd_variant.is_some()),
            ("linlccd_integrals", self.mp2.linlccd_integrals.is_some()),
        ] {
            if set && kind != "linlccd" {
                return Err(format!(
                    "[mp2] {key} is read by method.kind = \"linlccd\" only; kind = \
                     \"{kind}\" would silently ignore it"
                ));
            }
        }
        let exact = kind == "linlccd"
            && self.mp2.linlccd_integrals()? == ferric_cc::linlccd::LinLccdIntegrals::Exact;
        if exact && local {
            return Err(
                "[mp2] linlccd_integrals = \"exact\" is the canonical exact-integral \
                 LinLCCD; [local] runs its own localized RI solver. Remove one of them."
                    .to_string(),
            );
        }
        if kind == "linlccd" && self.molecule.multiplicity > 1 {
            // The open-shell route is `ferric_cc::linlccd_u`: RI integrals, and
            // the variants with an independent (PySCF + numpy) reference test.
            if exact {
                return Err(
                    "[mp2] linlccd_integrals = \"exact\" is closed-shell only (the open-shell \
                     LinLCCD, ferric_cc::linlccd_u, runs on RI integrals); the molecule has \
                     multiplicity > 1"
                        .to_string(),
                );
            }
            ferric_cc::linlccd_u::check_exposed_variant(self.mp2.linlccd_variant()?).map_err(
                |e| format!("[mp2] linlccd_variant: {e} (the molecule has multiplicity > 1)"),
            )?;
        }
        Ok(exact)
    }

    /// The kind/task rules of `[local]` and of the `[mp2]` keys a correlated
    /// kind with a local variant does not read. Every refusal is a key the run
    /// would otherwise silently ignore, or a combination no code path
    /// implements:
    ///
    /// * `[local]` on a kind without a local approximation;
    /// * `eps_sweep` on anything but `drpa`, `integral_direct` on anything but
    ///   `rimp2`;
    /// * a local run with `task != "energy"` (no local gradient exists) or an
    ///   open-shell molecule (every local path localizes one restricted
    ///   occupied space);
    /// * `[mp2] linlccd_variant` or `linlccd_integrals` on any kind but
    ///   `linlccd`, and `linlccd_integrals = "exact"` with `[local]`;
    /// * an `[mp2]` key the local method or the exact LinLCCD does not read
    ///   (`crate::key_table`; other runs are checked by
    ///   [`Config::validate_task_compat`]).
    pub fn validate_local(&self) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if self.local.is_some() && !methods::entry(kind).local {
            return Err(format!(
                "[local] applies to method.kind = {} only; kind = \"{kind}\" has no local \
                 approximation, so the section would be silently ignored. Remove [local].",
                methods::quoted(|m| m.local)
            ));
        }
        let model = self.local_model()?;
        let exact_linlccd = self.linlccd_key_scope(kind, model.is_some())?;
        if model.is_some() || exact_linlccd {
            key_table::check_section(self, "mp2")?;
        }
        let Some(model) = model else {
            return Ok(());
        };
        if kind == "rs-mp2-rpa" {
            self.validate_local_rs_mp2_rpa(&model)?;
        } else if self.local.as_ref().is_some_and(|l| l.subtraction.is_some()) {
            return Err(format!(
                "[local] subtraction chooses the long-range subtraction of method.kind = \
                 \"rs-mp2-rpa\"; kind = \"{kind}\" has none and would silently ignore it"
            ));
        }
        if model.is_sweep && kind != "drpa" {
            return Err(format!(
                "[local] eps_sweep is supported for method.kind = \"drpa\" only (got \
                 \"{kind}\"); use a single eps"
            ));
        }
        self.validate_local_direct(kind, &model)?;
        if task != "energy" {
            return Err(format!(
                "[local] scheme = \"amplitude-threshold\" supports task = \"energy\" only (got \
                 \"{task}\"): no local correlation method has a nuclear gradient. Remove \
                 [local] to run the exact method's {task}."
            ));
        }
        if self.molecule.multiplicity > 1 {
            return Err(format!(
                "[local] scheme = \"amplitude-threshold\" is closed-shell only (it localizes a \
                 single restricted occupied space), but the molecule has multiplicity = {}. \
                 Remove [local] to run the exact method.",
                self.molecule.multiplicity
            ));
        }
        Ok(())
    }
}

/// A written `df_j_aux`/`df_k_aux`-style key through the shared spelling
/// parser ([`AuxBasis::parse`](ferric_scf::options::AuxBasis::parse)):
/// "exact"/"none"/"off"/`""` mean no fit, anything else must name a bundled
/// fitting basis. Omitted stays `None`. The error names `key`.
pub fn parse_aux_key(
    key: &str,
    value: Option<&str>,
) -> Result<Option<ferric_scf::options::AuxBasis>, String> {
    value
        .map(ferric_scf::options::AuxBasis::parse)
        .transpose()
        .map_err(|e| format!("{key}: {e}"))
}

/// One line saying which Coulomb/exchange path an SCF (RHF/RKS, UHF/UKS,
/// ROHF/ROKS, or a double hybrid's KS reference) uses.
///
/// `None` and `Some("")` both mean conventional four-centre integrals here:
/// `""` is the explicit "do not density-fit" sentinel, and `None` only
/// reaches this from plain HF (`rhf`/`uhf`/`rohf` without a functional;
/// every Kohn-Sham run carries an aux basis, from `[scf]` or the RI-JK
/// default), where neither `solve_rhf` nor the open-shell solvers
/// auto-select one. The all-RI and all-exact lines are kept verbatim from
/// before the per-side split, so existing logs read the same.
///
/// `exchange_used = false` (a pure functional, whose exchange-mixing
/// coefficients are all zero) reports that no K is built at all, whatever
/// `df_k_aux` says: every SCF solver skips both the DF-K fitter and the K
/// build in that case.
///
/// Before this, the log matched only on `Some(aux)` and printed
/// `SCF J/K: RI-JK via ` (empty name) for `df_j_aux = ""`, i.e. for exactly
/// the run that had turned density fitting OFF.
pub fn describe_jk_path(
    df_j_aux: Option<&str>,
    df_k_aux: Option<&str>,
    exchange_used: bool,
) -> String {
    let fitted = |a: Option<&str>| a.filter(|s| !s.is_empty()).map(str::to_string);
    if !exchange_used {
        return match fitted(df_j_aux) {
            Some(j) => format!("RI-J via {j}; no K (pure functional)"),
            None => "exact J (four-centre); no K (pure functional)".to_string(),
        };
    }
    match (fitted(df_j_aux), fitted(df_k_aux)) {
        (Some(j), Some(k)) if j == k => format!("RI-JK via {j}"),
        (None, None) => "exact 4-index (set [scf] df_j_aux/df_k_aux for RI-JK)".to_string(),
        (j, k) => {
            let j = j.map_or_else(
                || "exact J (four-centre)".to_string(),
                |a| format!("RI-J via {a}"),
            );
            let k = k.map_or_else(
                || "exact K (four-centre)".to_string(),
                |a| format!("RI-K via {a}"),
            );
            format!("{j}, {k}")
        }
    }
}

#[cfg(test)]
mod compat_guard_tests {
    use super::*;

    /// The kinds with an open-shell route for `task = "energy"`, spelled out
    /// here independently of `OPEN_SHELL_ENERGY_KINDS`.
    const OPEN_SHELL_ENERGY_EXPECTED: [&str; 23] = [
        "uhf",
        "rohf",
        "ksdft",
        "rimp2",
        "oo-rimp2",
        "att-rimp2",
        "scs-mp2",
        "scs-mp2-2terfc",
        "laplace-sos-mp2",
        "rs-mp2-rpa",
        "pdep-rpa",
        "gw",
        "mp2-v",
        "tda",
        "tddft",
        "b2plyp",
        "dsd-pbep86",
        "ccsd",
        "ccsd(t)",
        "opmp3",
        "mp3",
        "linlccd",
        "rpax",
    ];

    fn cfg(kind: &str, task: &str, extra: &str) -> Config {
        let src = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\
             [basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n{extra}"
        );
        toml::from_str::<Config>(&src).expect("test config must parse")
    }

    /// Every kind and spin: an energy's omitted J/K is exact. Only the
    /// geometry tasks of the Kohn-Sham kinds and of the RI-MP2 family fit.
    #[test]
    fn omitted_jk_of_every_kind() {
        use ferric_scf::scf_jk::ScfJkMode;
        let functional = "[dft]\nfunctional = \"PBE0\"\n[rpa]\nxc = \"PBE\"\n\
                          [tddft]\nxc = \"PBE0\"\n";
        for m in methods::METHODS {
            for extra in ["", functional] {
                for mult in [1, 3] {
                    let of = |task: &str| {
                        let mut c = cfg(m.kind, task, extra);
                        c.molecule.multiplicity = mult;
                        c.omitted_scf_jk(task)
                    };
                    let who = format!("{} x{mult} {extra:?}", m.kind);
                    let energy = of("energy");
                    assert_eq!(energy.mode, ScfJkMode::Exact, "{who}");
                    assert_eq!(energy.fit(), Ok(None), "{who}");
                    let fits = m.gradient_takes_scf_jk() || (!extra.is_empty() && m.is_scf());
                    if fits {
                        for task in ["optimize", "frequencies"] {
                            assert_eq!(of(task).mode, ScfJkMode::RiJk, "{who} {task}");
                        }
                    } else if extra.is_empty() {
                        assert_eq!(of("optimize").mode, ScfJkMode::Exact, "{who}");
                    }
                }
            }
        }
    }

    /// `(n_radial, n_angular, prune, weight_cut)` of the run's main KS grid.
    type GridKey = (
        usize,
        usize,
        Option<ferric_dft::prune::PruneScheme>,
        Option<f64>,
    );
    fn main_grid_key(c: &Config) -> Option<GridKey> {
        let prune = c
            .dft
            .grid_prune
            .as_deref()
            .and_then(|s| ferric_dft::prune::PruneScheme::parse_config_str(s).unwrap());
        c.main_dft_grid(prune)
            .unwrap()
            .map(|g| (g.n_radial, g.n_angular, g.prune, g.weight_cut))
    }

    /// (a) With no grid key every kind passes `None`, the default grid of its
    /// functional, and that functional is the one the kind integrates.
    #[test]
    fn a_run_without_grid_keys_takes_its_functionals_default_grid() {
        let cases = [
            ("tda", "[tddft]\nxc = \"PBE\"\n", Some("PBE")),
            ("tddft", "[tddft]\nxc = \"r2SCAN\"\n", Some("r2SCAN")),
            ("tda", "", None),
            ("ksdft", "[dft]\nfunctional = \"r2SCAN\"\n", Some("r2SCAN")),
            ("rhf", "[dft]\nfunctional = \"SCAN\"\n", Some("SCAN")),
            ("pdep-rpa", "[rpa]\nxc = \"r2SCAN\"\n", Some("r2SCAN")),
            // A stray [tddft] xc on a non-TDDFT kind must not reach its grid.
            (
                "ksdft",
                "[dft]\nfunctional = \"PBE\"\n[tddft]\nxc = \"r2SCAN\"\n",
                Some("PBE"),
            ),
        ];
        for (kind, extra, xc) in cases {
            let c = cfg(kind, "energy", extra);
            assert_eq!(main_grid_key(&c), None, "{kind} {extra}");
            assert_eq!(c.ks_grid_functional().as_deref(), xc, "{kind} {extra}");
        }
    }

    /// (b) Any one explicit grid key wins; the unset sizes stay the meta-GGA
    /// default's, for the ground state as for the response.
    #[test]
    fn explicit_grid_keys_keep_the_meta_gga_default_sizes() {
        use ferric_dft::prune::PruneScheme;
        let cut = Some(ferric_dft::grid::DEFAULT_WEIGHT_CUT);
        let cases = [
            (
                "grid_radial = 99\n",
                (99, 434, Some(PruneScheme::NwchemRadial), cut),
            ),
            (
                "grid_angular = 302\n",
                (150, 302, Some(PruneScheme::NwchemRadial), cut),
            ),
            ("grid_prune = \"none\"\n", (150, 434, None, cut)),
            (
                "grid_weight_cut = 0\n",
                (150, 434, Some(PruneScheme::NwchemRadial), None),
            ),
        ];
        for (keys, want) in cases {
            for (kind, extra) in [
                ("tda", format!("[tddft]\nxc = \"r2SCAN\"\n[dft]\n{keys}")),
                ("ksdft", format!("[dft]\nfunctional = \"r2SCAN\"\n{keys}")),
            ] {
                let c = cfg(kind, "energy", &extra);
                assert_eq!(main_grid_key(&c), Some(want), "{kind} {keys}");
            }
        }
    }

    /// Pre-fix, every one of these ran and reported a result WITHOUT the key
    /// (e.g. `rimp2` + PBE printed the RHF-based RI-MP2 energy). If
    /// `validate_dft_section` is reverted to `Ok(())`, every `expect_err`
    /// below panics; if a correlated kind became an SCF kind in the table, that
    /// kind's `expect_err` panics.
    #[test]
    fn dft_keys_a_kind_never_reads_are_refused() {
        for kind in ["rimp2", "pdep-rpa", "tddft", "ccsd", "mp3"] {
            let e = cfg(kind, "energy", "[dft]\nfunctional = \"PBE\"\n")
                .validate_dft_section()
                .expect_err(kind);
            assert!(e.contains("[dft] functional") && e.contains(kind), "{e}");
        }
        // pdep-rpa must point at the key it DOES read.
        let e = cfg("pdep-rpa", "energy", "[dft]\nfunctional = \"PBE\"\n")
            .validate_dft_section()
            .unwrap_err();
        assert!(e.contains("[rpa] xc"), "{e}");

        let e = cfg(
            "ksdft",
            "energy",
            "[dft]\nfunctional = \"PBE\"\nlambda = 0.5\n",
        )
        .validate_dft_section()
        .unwrap_err();
        assert!(e.contains("lambda"), "{e}");
        let e = cfg("rhf", "energy", "[dft]\ngrid_prune = \"nwchem\"\n")
            .validate_dft_section()
            .unwrap_err();
        assert!(e.contains("grid_prune"), "{e}");
    }

    /// Reachability: every combination the CLI DOES honour must still pass,
    /// or the refusals above would pass for a guard that rejects everything.
    #[test]
    fn dft_keys_a_kind_reads_still_pass() {
        let ok = [
            (
                "ksdft",
                "[dft]\nfunctional = \"PBE\"\ngrid_prune = \"nwchem\"\n",
            ),
            ("wb97x-l-v", "[dft]\nlambda = 0.6\nomega = 0.1\n"),
            ("b2plyp", "[dft]\nfunctional = \"B2PLYP\"\n"),
            (
                "pdep-rpa",
                "[rpa]\nxc = \"PBE\"\n[dft]\ngrid_prune = \"nwchem\"\n",
            ),
            (
                "tddft",
                "[tddft]\nxc = \"PBE\"\n[dft]\ngrid_prune = \"nwchem\"\n",
            ),
            // "none" asks for no pruning, so it is harmless on any kind.
            ("rhf", "[dft]\ngrid_prune = \"none\"\n"),
            ("uhf", ""),
            // A functional promotes the SCF-only kinds to RKS/UKS/ROKS, and
            // then their grid is real, so pruning it is meaningful.
            ("rhf", "[dft]\nfunctional = \"PBE\"\n"),
            (
                "uhf",
                "[dft]\nfunctional = \"PBE\"\ngrid_prune = \"nwchem\"\n",
            ),
            ("rohf", "[dft]\nfunctional = \"B3LYP\"\n"),
        ];
        for (kind, extra) in ok {
            assert_eq!(
                cfg(kind, "energy", extra).validate_dft_section(),
                Ok(()),
                "{kind}: {extra}"
            );
        }
    }

    /// The functional-promotion table `run()` relies on. `ks_functional`
    /// decides whether the SCF gets an `xc` (reverting the `"rhf" | "uhf" |
    /// "rohf"` arm makes `uhf` + PBE plain UHF again and fails the second
    /// assertion); `dispatch_kind` decides which solver runs (reverting its
    /// `ksdft if multiplicity > 1` arm sends a doublet to `solve_rhf`, which
    /// refuses it, and fails the `"uhf"` assertion).
    #[test]
    fn a_functional_promotes_the_scf_kinds_to_kohn_sham() {
        let pbe = "[dft]\nfunctional = \"PBE\"\n";
        // No default functional: the run is refused before it reads this.
        assert_eq!(cfg("ksdft", "energy", "").ks_functional(), None);
        let e = cfg("ksdft", "energy", "")
            .validate_dft_section()
            .unwrap_err();
        assert!(e.contains("needs a functional"), "{e}");
        assert!(cfg("rhf", "energy", "").validate_dft_section().is_ok());
        assert_eq!(
            cfg("uhf", "energy", pbe).ks_functional().as_deref(),
            Some("PBE")
        );
        assert_eq!(
            cfg("rohf", "energy", pbe).ks_functional().as_deref(),
            Some("PBE")
        );
        assert_eq!(
            cfg("rhf", "energy", pbe).ks_functional().as_deref(),
            Some("PBE")
        );
        // Anchors: plain HF stays HF, and a correlated kind never gets one.
        assert_eq!(cfg("uhf", "energy", "").ks_functional(), None);
        assert_eq!(cfg("rimp2", "energy", "").ks_functional(), None);

        assert_eq!(cfg("ksdft", "energy", pbe).dispatch_kind(2), "uhf");
        assert_eq!(cfg("ksdft", "energy", pbe).dispatch_kind(1), "ksdft");
        assert_eq!(cfg("rhf", "energy", pbe).dispatch_kind(1), "ksdft");
        assert_eq!(cfg("rhf", "energy", "").dispatch_kind(1), "rhf");
        assert_eq!(cfg("rohf", "energy", pbe).dispatch_kind(2), "rohf");
        assert_eq!(cfg("rimp2", "energy", "").dispatch_kind(3), "rimp2");

        // `uhf` + PBE and `ksdft` + PBE on the same doublet are the same
        // calculation.
        for task in ["energy", "optimize"] {
            let (uhf, ks) = (cfg("uhf", task, pbe), cfg("ksdft", task, pbe));
            assert_eq!(uhf.scf_functional().as_deref(), Some("PBE"));
            assert_eq!(uhf.scf_functional(), ks.scf_functional());
            assert_eq!(uhf.omitted_scf_jk(task), ks.omitted_scf_jk(task));
        }
        assert_eq!(cfg("uhf", "energy", "").scf_functional(), None);
    }

    /// `[cc] fno_threshold` / `fno_retained`: ranges, exclusivity, kind and
    /// reference scope, all errors rather than clamps.
    #[test]
    fn cc_fno_keys_are_strict_and_scoped() {
        use ferric_cc::fno::FnoCriterion;
        let with = |kind: &str, mult: usize, body: &str| {
            let text = format!(
                "[molecule]\nxyz = \"w.xyz\"\nmultiplicity = {mult}\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"{kind}\"\n{body}"
            );
            let cfg: Config = toml::from_str(&text).unwrap();
            cfg.validate_loaded_values()
                .and_then(|_| cfg.validate_cli_wired_keys())
                .and_then(|_| cfg.cc_fno())
        };
        for kind in ["ccsd", "ccsd(t)"] {
            assert_eq!(with(kind, 1, ""), Ok(None));
            assert_eq!(
                with(kind, 1, "[cc]\nfno_threshold = 1e-4\n"),
                Ok(Some(FnoCriterion::Occupation(1e-4)))
            );
            assert_eq!(
                with(kind, 1, "[cc]\nfno_threshold = 0\n"),
                Ok(Some(FnoCriterion::Occupation(0.0)))
            );
            assert_eq!(
                with(kind, 1, "[cc]\nfno_retained = 0.995\n"),
                Ok(Some(FnoCriterion::Retained(0.995)))
            );
            for bad in [
                "fno_threshold = -1e-4",
                "fno_retained = 0",
                "fno_retained = 1.5",
                "fno_retained = nan",
                "fno_threshold = inf",
            ] {
                let e = with(kind, 1, &format!("[cc]\n{bad}\n")).unwrap_err();
                assert!(e.contains("[cc] fno_"), "{bad}: {e}");
            }
            let e = with(kind, 1, "[cc]\nfno_threshold = 1e-4\nfno_retained = 0.99\n").unwrap_err();
            assert!(e.contains("exclusive"), "{e}");
            let e = with(kind, 3, "[cc]\nfno_retained = 0.99\n").unwrap_err();
            assert!(e.contains("[cc]"), "{e}");
        }
        let e = with("eom-ccsd", 1, "[cc]\nfno_retained = 0.99\n").unwrap_err();
        assert!(
            e.contains("fno_threshold / fno_retained") && e.contains("excitation"),
            "{e}"
        );
        let e = with("rimp2", 1, "[cc]\nfno_retained = 0.99\n").unwrap_err();
        assert!(e.contains("[cc]") && e.contains("rimp2"), "{e}");
    }

    /// `[cc]` is read by `ccsd`/`ccsd(t)` only, and its `ladder` is strict.
    #[test]
    fn cc_section_is_kind_scoped_and_strict() {
        let with = |kind: &str, body: &str| {
            let text = format!(
                "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"{kind}\"\n{body}"
            );
            let cfg: Config = toml::from_str(&text).unwrap();
            cfg.validate_loaded_values()
                .and_then(|_| cfg.validate_cli_wired_keys())
                .map(|_| cfg.cc_ladder().unwrap())
        };
        for kind in ["ccsd", "ccsd(t)", "eom-ccsd"] {
            for (v, want) in [
                ("auto", ferric_cc::CcsdLadder::Auto),
                ("dense", ferric_cc::CcsdLadder::Dense),
                ("ri", ferric_cc::CcsdLadder::Ri),
            ] {
                assert_eq!(with(kind, &format!("[cc]\nladder = \"{v}\"\n")), Ok(want));
            }
            assert_eq!(with(kind, ""), Ok(ferric_cc::CcsdLadder::Auto));
            let e = with(kind, "[cc]\nladder = \"direct\"\n").unwrap_err();
            assert!(e.contains("[cc] ladder") && e.contains("direct"), "{e}");
        }
        for kind in ["ccd", "rimp2", "linlccd", "rhf"] {
            let e = with(kind, "[cc]\nladder = \"ri\"\n").unwrap_err();
            assert!(e.contains("[cc]") && e.contains(kind), "{kind}: {e}");
        }
        let typo: Result<Config, _> = toml::from_str(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"ccsd\"\n[cc]\nladdr = \"ri\"\n",
        );
        assert!(typo.is_err(), "deny_unknown_fields must bite inside [cc]");
        let open: Config = toml::from_str(
            "[molecule]\nxyz = \"w.xyz\"\nmultiplicity = 3\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"ccsd\"\n[cc]\nladder = \"ri\"\n",
        )
        .unwrap();
        let e = open.validate_cli_wired_keys().unwrap_err();
        assert!(e.contains("[cc]") && e.contains("multiplicity = 3"), "{e}");
    }

    /// `[eom]` is read by `eom-ccsd` only, its values are strict, and its
    /// keys reach the library config.
    #[test]
    fn eom_section_is_kind_scoped_and_strict() {
        let with = |kind: &str, body: &str| {
            let text = format!(
                "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"{kind}\"\n{body}"
            );
            let cfg: Config = toml::from_str(&text).unwrap();
            cfg.validate_loaded_values()
                .and_then(|_| cfg.validate_cli_wired_keys())
                .and_then(|_| cfg.eom_config(None))
        };
        let c = with(
            "eom-ccsd",
            "[eom]\nn_roots = 3\nconv_tol = 1e-7\nmax_iter = 40\nmax_space = 30\n",
        )
        .unwrap();
        assert_eq!(
            (c.n_roots, c.conv_tol, c.max_iter, c.max_space),
            (3, 1e-7, 40, Some(30))
        );
        assert_eq!(
            with("eom-ccsd", "").unwrap(),
            ferric_cc::eom_ccsd::EomCcsdConfig::default()
        );
        for bad in [
            "n_roots = 0",
            "conv_tol = 0.0",
            "max_iter = 0",
            "max_space = 0",
        ] {
            let e = with("eom-ccsd", &format!("[eom]\n{bad}\n")).unwrap_err();
            assert!(e.contains("[eom]"), "{bad}: {e}");
        }
        for kind in ["ccsd", "tda", "rhf"] {
            let e = with(kind, "[eom]\nn_roots = 2\n").unwrap_err();
            assert!(e.contains("[eom]") && e.contains(kind), "{kind}: {e}");
        }
        let typo: Result<Config, _> = toml::from_str(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"eom-ccsd\"\n[eom]\nnroots = 2\n",
        );
        assert!(typo.is_err(), "deny_unknown_fields must bite inside [eom]");
    }

    /// `[adc2]` is read by `adc2` only, its values are strict, and its keys
    /// reach the library config.
    #[test]
    fn adc2_section_is_kind_scoped_and_strict() {
        let with = |kind: &str, body: &str| {
            let cfg = cfg(kind, "energy", body);
            cfg.validate_loaded_values()
                .and_then(|_| cfg.validate_cli_wired_keys())
                .and_then(|_| cfg.adc2_config(None))
        };
        let body = "[adc2]\nn_roots = 3\nconv_tol = 1e-7\nomega_tol = 1e-9\n\
                    max_iter = 40\nmax_newton = 12\nmax_space = 30\n";
        let want = ferric_cc::adc2::Adc2Config {
            n_roots: 3,
            conv_tol: 1e-7,
            omega_tol: 1e-9,
            max_iter: 40,
            max_newton: 12,
            max_space: Some(30),
            memory_budget_bytes: None,
        };
        assert_eq!(with("adc2", body).unwrap(), want);
        assert_eq!(with("adc2", "").unwrap(), Default::default());
        for bad in [
            "n_roots = 0",
            "conv_tol = 0.0",
            "omega_tol = -1.0",
            "max_iter = 0",
            "max_newton = 0",
            "max_space = 0",
        ] {
            let e = with("adc2", &format!("[adc2]\n{bad}\n")).unwrap_err();
            assert!(e.contains("[adc2]"), "{bad}: {e}");
        }
        for kind in ["cc2", "eom-ccsd", "rhf"] {
            let e = with(kind, "[adc2]\nn_roots = 2\n").unwrap_err();
            assert!(e.contains("[adc2]") && e.contains(kind), "{kind}: {e}");
        }
    }

    /// Before the guard, `rimp2` on triplet water returned the singlet, and
    /// the closed-shell-only kinds below still have no open-shell route. If
    /// `validate_multiplicity` is reverted to `Ok(())`, every `is_err()`
    /// below fails.
    #[test]
    fn closed_shell_kinds_refuse_an_open_shell_molecule() {
        for kind in [
            "rhf",
            "ccd",
            "eom-ccsd",
            "cc2",
            "adc2",
            "drpa",
            "laplace-mp2",
            "bse-tda",
            "wb97x-l-v",
        ] {
            let e = cfg(kind, "energy", "")
                .validate_multiplicity(3)
                .expect_err(kind);
            assert!(e.contains("multiplicity = 3"), "{kind}: {e}");
        }
        // Open-shell OO-RI-MP2 and UCCSD(T) have no nuclear gradient: their
        // energy route must not leak into the other tasks, and the message
        // must say why.
        for (kind, task) in [
            ("oo-rimp2", "optimize"),
            ("oo-rimp2", "frequencies"),
            ("ccsd", "optimize"),
            ("ccsd(t)", "frequencies"),
        ] {
            let e = cfg(kind, task, "")
                .validate_multiplicity(3)
                .expect_err(kind);
            assert!(e.contains("task = \"energy\""), "{kind}/{task}: {e}");
        }
    }

    /// `[scf] diis` (energy-based flavours) and `smearing_sigma` are read by
    /// the closed-shell driver only. On an open-shell run they were silently
    /// ignored; they are refused, and the same keys on a closed-shell run, and
    /// the keys the open-shell solvers do read, still pass.
    #[test]
    fn open_shell_runs_refuse_the_closed_shell_only_scf_keys() {
        for kind in ["uhf", "rohf"] {
            for (key, needle) in [
                ("diis = \"adiis\"", "[scf] diis"),
                ("diis = \"ediis\"", "[scf] diis"),
                ("smearing_sigma = 0.01", "[scf] smearing_sigma"),
            ] {
                let c = cfg(kind, "energy", &format!("[scf]\n{key}\n"));
                let e = c.validate_open_shell_scf_keys(1).expect_err(key);
                assert!(e.contains(needle), "{kind} {key}: {e}");
            }
        }
        // A multiplicity > 1 run of a post-SCF kind reaches UHF too.
        let c = cfg("rimp2", "energy", "[scf]\nsmearing_sigma = 0.01\n");
        assert!(c.validate_open_shell_scf_keys(2).is_err());
        // Reachability: closed-shell runs, plain Pulay, and the keys the
        // open-shell drivers read all pass.
        let c = cfg(
            "rhf",
            "energy",
            "[scf]\ndiis = \"adiis\"\nsmearing_sigma = 0.01\n",
        );
        assert!(c.validate_open_shell_scf_keys(1).is_ok());
        let c = cfg(
            "uhf",
            "energy",
            "[scf]\ndiis = \"pulay\"\nlevel_shift = 0.2\nmom_after_iter = 5\n",
        );
        assert!(c.validate_open_shell_scf_keys(2).is_ok());
    }

    /// Reachability: a guard that refused everything would pass the test
    /// above. Singlets always pass; the open-shell-capable kinds pass for the
    /// tasks they support, and ONLY those. Removing `ksdft`/`rimp2`/
    /// `oo-rimp2` from `open_shell_kinds` (i.e. restoring the refusal) fails
    /// the second and third loops.
    /// The attenuated, SCS and RS-MP2 + LR-RPA kinds take a UHF reference for
    /// an energy. Removing any of them from `OPEN_SHELL_ENERGY_KINDS` fails
    /// this test.
    #[test]
    fn attenuated_scs_and_rs_kinds_pass_at_multiplicity_two() {
        for kind in ["att-rimp2", "scs-mp2", "scs-mp2-2terfc", "rs-mp2-rpa"] {
            assert!(
                cfg(kind, "energy", "").validate_multiplicity(2).is_ok(),
                "{kind}"
            );
        }
    }

    /// Laplace SOS-MP2 has an open shell in its `mo` formulation only.
    #[test]
    fn laplace_sos_mp2_takes_an_open_shell_in_the_mo_formulation_only() {
        let sos = |form: &str, mult| {
            let extra = format!("[mp2]\nsos_formulation = \"{form}\"\n");
            cfg("laplace-sos-mp2", "energy", &extra).validate_multiplicity(mult)
        };
        assert!(sos("mo", 2).is_ok());
        for form in ["ao", "ao-sparse", "local"] {
            assert!(sos(form, 1).is_ok(), "{form}");
            let e = sos(form, 2).expect_err(form);
            assert!(e.contains("closed-shell") && e.contains(form), "{e}");
        }
    }

    #[test]
    fn open_shell_capable_kinds_and_all_singlets_pass() {
        for kind in ["rhf", "ksdft", "rimp2", "ccsd"] {
            assert!(
                cfg(kind, "energy", "").validate_multiplicity(1).is_ok(),
                "{kind}"
            );
        }
        for kind in OPEN_SHELL_ENERGY_EXPECTED {
            assert!(
                cfg(kind, "energy", "").validate_multiplicity(2).is_ok(),
                "{kind}"
            );
        }
        for kind in ["uhf", "rohf", "ksdft"] {
            for task in ["optimize", "frequencies"] {
                assert!(
                    cfg(kind, task, "").validate_multiplicity(3).is_ok(),
                    "{kind}/{task}"
                );
            }
        }
        // pdep-rpa's OPTIMIZER builds an RHF reference, so the energy-task
        // exemption must not leak into the gradient task.
        assert!(cfg("pdep-rpa", "optimize", "")
            .validate_multiplicity(3)
            .is_err());
    }

    /// The MP2-based double hybrids take an open-shell molecule on a UKS
    /// reference for the energy task only: no nuclear gradient exists for
    /// them, and wB97X-L-V stays closed shell. Dropping them from
    /// `OPEN_SHELL_ENERGY_KINDS` fails the first assert; leaking them into the
    /// optimize list fails the second.
    #[test]
    fn open_shell_double_hybrids_are_energy_only() {
        for kind in ["b2plyp", "dsd-pbep86"] {
            assert!(cfg(kind, "energy", "").validate_multiplicity(2).is_ok());
            for task in ["optimize", "frequencies"] {
                let e = cfg(kind, task, "")
                    .validate_multiplicity(2)
                    .expect_err(kind);
                assert!(e.contains("multiplicity = 2"), "{kind}/{task}: {e}");
            }
        }
        let e = cfg("wb97x-l-v", "energy", "")
            .validate_multiplicity(2)
            .unwrap_err();
        assert!(e.contains("open-shell wB97X-L-V"), "{e}");
        // Kinds without any gradient say so rather than name an RHF path.
        let e = cfg("mp2-v", "optimize", "")
            .validate_multiplicity(2)
            .unwrap_err();
        assert!(e.contains("no nuclear gradient"), "{e}");
    }

    /// `[dft] dispersion` on a double hybrid selects the kind's own D3(BJ)
    /// set. "d3bj" and "d3(bj)" do; a named functional (a substituted fit),
    /// MBD, and an unknown value are errors, and no key is `false`.
    #[test]
    fn double_hybrid_d3bj_accepts_only_its_own_set() {
        for kind in ["b2plyp", "dsd-pbep86"] {
            assert_eq!(cfg(kind, "energy", "").double_hybrid_d3bj(), Ok(false));
            for spec in ["d3bj", "D3(BJ)"] {
                let extra = format!("[dft]\ndispersion = \"{spec}\"\n");
                assert_eq!(cfg(kind, "energy", &extra).double_hybrid_d3bj(), Ok(true));
            }
            for spec in ["d3bj(pbe)", "mbd", "d2"] {
                let extra = format!("[dft]\ndispersion = \"{spec}\"\n");
                let e = cfg(kind, "energy", &extra)
                    .double_hybrid_d3bj()
                    .expect_err(spec);
                assert!(e.contains(kind) && e.contains("d3bj"), "{spec}: {e}");
            }
        }
    }

    /// mp3, linlccd and rpax take an open-shell molecule for the energy task
    /// only (no gradient), and the open-shell LinLCCD refuses what has no
    /// independent reference: `full`, the exact-integral route and `[local]`.
    #[test]
    fn open_shell_mp3_linlccd_rpax_are_energy_only_and_linlccd_refuses_full() {
        for kind in ["mp3", "linlccd", "rpax"] {
            assert!(cfg(kind, "energy", "").validate_multiplicity(2).is_ok());
            for task in ["optimize", "frequencies"] {
                let e = cfg(kind, task, "").validate_multiplicity(2).unwrap_err();
                assert!(e.contains("task = \"energy\" only"), "{kind}/{task}: {e}");
            }
        }
        let open = |extra: &str| {
            let mut c = cfg("linlccd", "energy", extra);
            c.molecule.multiplicity = 2;
            c.validate_local()
        };
        assert!(open("").is_ok());
        assert!(open("[mp2]\nlinlccd_variant = \"hh\"\n").is_ok());
        assert!(open("[mp2]\nlinlccd_variant = \"drivers-only\"\n").is_ok());
        for (extra, what) in [
            ("[mp2]\nlinlccd_variant = \"full\"\n", "full"),
            ("[mp2]\nlinlccd_integrals = \"exact\"\n", "exact"),
            (
                "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n",
                "multiplicity",
            ),
        ] {
            let e = open(extra).unwrap_err();
            assert!(e.contains(what), "{extra}: {e}");
        }
        // Closed-shell keeps both.
        assert!(
            cfg("linlccd", "energy", "[mp2]\nlinlccd_variant = \"full\"\n")
                .validate_local()
                .is_ok()
        );
    }

    /// rimp2, scs-mp2, att-rimp2 and scs-mp2-2terfc optimize an open shell on
    /// the U-RI-MP2 gradient (Coulomb, spin-scaled, erfc/terfc, two-cutoff SCS
    /// terfc) and take frequencies by finite differences of it; oo-rimp2's
    /// optimize stays closed-shell only. Dropping any of the four
    /// from `OPEN_SHELL_OPTIMIZE_KINDS` fails its assert.
    #[test]
    fn open_shell_rimp2_optimize_is_admitted_and_nothing_else_new() {
        assert!(cfg("rimp2", "optimize", "")
            .validate_multiplicity(2)
            .is_ok());
        assert!(cfg("rimp2", "frequencies", "")
            .validate_multiplicity(2)
            .is_ok());
        for task in ["optimize", "frequencies"] {
            assert!(cfg("scs-mp2", task, "").validate_multiplicity(2).is_ok());
            assert!(cfg("att-rimp2", task, "").validate_multiplicity(2).is_ok());
            assert!(cfg("scs-mp2-2terfc", task, "")
                .validate_multiplicity(2)
                .is_ok());
        }
        assert!(cfg("oo-rimp2", "optimize", "")
            .validate_multiplicity(2)
            .is_err());
        // rs-mp2-rpa has an open-shell energy and no gradient: the energy
        // route must not leak into the gradient tasks.
        for task in ["optimize", "frequencies"] {
            assert!(cfg("rs-mp2-rpa", task, "")
                .validate_multiplicity(2)
                .is_err());
        }
    }

    /// Pre-fix, pdep-rpa + optimize + `[rpa] xc = "PBE"` ran RPA@HF and
    /// printed "(RHF + RPA)". Reverting `validate_task_compat` to `Ok(())`
    /// fails the `expect_err`; the two `Ok` cases are its reachability
    /// anchor (the same xc on the energy task, and optimize without xc).
    #[test]
    fn rpa_optimize_refuses_a_ks_reference_it_cannot_build() {
        let xc = "[rpa]\nxc = \"PBE\"\n";
        let e = cfg("pdep-rpa", "optimize", xc)
            .validate_task_compat()
            .expect_err("pdep-rpa optimize with [rpa] xc");
        assert!(e.contains("[rpa] xc") && e.contains("RHF"), "{e}");
        assert_eq!(cfg("pdep-rpa", "energy", xc).validate_task_compat(), Ok(()));
        assert_eq!(
            cfg("pdep-rpa", "optimize", "").validate_task_compat(),
            Ok(())
        );
    }

    /// An omitted `[scf] jk` resolves through [`Config::omitted_scf_jk`]:
    /// exact for an energy, RI-JK on the basis-matched set for an MP2-family
    /// gradient task (exact when a key only the four-centre route reads is
    /// set), `None` off the governed kinds.
    #[test]
    fn omitted_jk_is_exact_except_for_an_mp2_gradient_task() {
        use ferric_scf::scf_jk::ScfJkMode;
        let choice = |kind: &str, task: &str, extra: &str| {
            cfg(kind, task, &format!("[scf]\n{extra}")).scf_jk_choice(task)
        };
        for kind in ["rimp2", "rs-mp2-rpa", "mp2-v", "laplace-mp2"] {
            let unset = choice(kind, "energy", "").unwrap().unwrap();
            assert_eq!((unset.mode, unset.aux), (ScfJkMode::Exact, None), "{kind}");
        }
        assert_eq!(choice("rhf", "energy", ""), Ok(None));
        // "rijk" written out takes the matched set of the fitted default.
        let tz = |task: &str, extra: &str| {
            let mut c = cfg("rimp2", task, extra);
            c.basis.name = Some("cc-pvtz".into());
            c.scf_jk_choice(task).unwrap().unwrap()
        };
        let named = tz("energy", "[scf]\njk = \"rijk\"\n");
        assert_eq!(named.aux, tz("optimize", "").aux);
        assert_eq!(
            named.aux.as_ref().map(ferric_scf::FitBasis::label),
            Some("cc-pvtz-jkfit")
        );
        // The MP2 optimizations are fitted; an explicit "exact" still wins.
        for (kind, task) in ["rimp2", "scs-mp2", "oo-rimp2"]
            .into_iter()
            .flat_map(|k| ["optimize", "frequencies"].map(move |t| (k, t)))
        {
            let opt_default = choice(kind, task, "").unwrap().unwrap();
            assert_eq!(opt_default.mode, ScfJkMode::RiJk, "{kind}");
            assert_eq!(
                opt_default.aux.as_ref().map(ferric_scf::FitBasis::label),
                Some("def2-universal-jkfit"),
                "{kind}"
            );
            let exact = choice(kind, task, "jk = \"exact\"\n").unwrap().unwrap();
            assert_eq!(exact.mode, ScfJkMode::Exact, "{kind}");
        }
        // A task the rule does not govern is untouched.
        assert_eq!(
            choice("rimp2", "frequencies", "").map(|c| c.is_some()),
            Ok(true)
        );
        assert_eq!(choice("pdep-rpa", "frequencies", ""), Ok(None));
        // Open shell: the optimization and frequencies take the fitted
        // default, the energy stays four-centre.
        let open = |kind: &str, task: &str| {
            let mut c = cfg(kind, task, "[scf]\n");
            c.molecule.multiplicity = 2;
            c.scf_jk_choice(task)
        };
        for kind in ["rimp2", "scs-mp2"] {
            for task in ["optimize", "frequencies"] {
                let opt = open(kind, task).unwrap().unwrap();
                assert_eq!(opt.mode, ScfJkMode::RiJk, "{kind} {task}");
                assert_eq!(
                    opt.aux.as_ref().map(ferric_scf::FitBasis::label),
                    Some("def2-universal-jkfit"),
                    "{kind} {task}"
                );
            }
            let energy = open(kind, "energy").unwrap().unwrap();
            assert_eq!(
                (energy.mode, energy.aux),
                (ScfJkMode::Exact, None),
                "{kind}"
            );
        }
        // `jk_digest`, `gc_rotation` and `gc_kernel` do not move an omitted jk: the
        // MP2 kinds resolve the same fitted route with or without them.
        for (kind, task) in [
            ("rimp2", "optimize"),
            ("rimp2", "frequencies"),
            ("scs-mp2", "optimize"),
            ("att-rimp2", "optimize"),
            ("oo-rimp2", "optimize"),
        ] {
            let none = choice(kind, task, "").unwrap().unwrap();
            assert_eq!(none.mode, ScfJkMode::RiJk, "{kind} {task}");
            for key in [
                "jk_digest = \"pair\"",
                "jk_digest = \"legacy\"",
                "gc_rotation = \"off\"",
                "gc_rotation = \"auto\"",
                "gc_rotation = \"rot1\"",
                "gc_kernel = \"auto\"",
                "gc_kernel = \"off\"",
            ] {
                let with = choice(kind, task, &format!("{key}\n")).unwrap().unwrap();
                assert_eq!(with, none, "{kind} {task} {key}");
            }
        }
        // A key only the four-centre route reads keeps an omitted jk exact.
        for key in [
            "k_builder = \"link\"",
            "eri = \"incore\"",
            "df_increments = true",
            "df_guess = true",
        ] {
            let kept = choice("rimp2", "optimize", &format!("{key}\n"))
                .unwrap()
                .unwrap();
            assert_eq!((kept.mode, kept.aux), (ScfJkMode::Exact, None), "{key}");
        }
    }

    /// The `[scf] jk` keys go through `ferric_scf::scf_jk::ScfJk::resolve`:
    /// each mode lands on the expected `RhfConfig` fields, and every
    /// conflict is refused with the CLI's own key names.
    #[test]
    fn scf_jk_keys_resolve_through_the_shared_rule() {
        use ferric_scf::scf_jk::ScfJkMode;
        let choice = |kind: &str, task: &str, extra: &str| {
            cfg(kind, task, &format!("[scf]\n{extra}")).scf_jk_choice(task)
        };
        let exact = choice("rimp2", "energy", "jk = \"exact\"\n")
            .unwrap()
            .unwrap();
        assert_eq!((exact.mode, exact.aux), (ScfJkMode::Exact, None));
        // The explicit df_*_aux spelling leaves the run untouched.
        assert_eq!(
            choice("rimp2", "energy", "df_j_aux = \"def2-universal-jkfit\"\n"),
            Ok(None)
        );
        let rijk = choice("scs-mp2", "energy", "jk = \"rijk\"\n")
            .unwrap()
            .unwrap();
        assert_eq!(rijk.mode, ScfJkMode::RiJk);
        assert_eq!(
            rijk.aux.as_ref().map(ferric_scf::FitBasis::label),
            Some("def2-universal-jkfit")
        );
        let mut rc = ferric_scf::rhf::RhfConfig::default();
        choice(
            "rimp2",
            "energy",
            "jk = \"rijcosx\"\njk_aux = \"cc-pvtz-jkfit\"\n",
        )
        .unwrap()
        .unwrap()
        .apply(&mut rc);
        assert_eq!(
            rc.df_j_aux
                .as_ref()
                .map(ferric_scf::options::AuxBasis::label),
            Some("cc-pvtz-jkfit")
        );
        assert_eq!(
            (rc.df_k_aux, rc.k_builder),
            (None, Some(ferric_scf::options::KBuilderKind::Cosx))
        );
        let mut rs = ferric_scf::rhf::RhfConfig::default()
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
            .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap());
        choice("rs-mp2-rpa", "energy", "jk = \"exact\"\n")
            .unwrap()
            .unwrap()
            .apply(&mut rs);
        assert_eq!((rs.df_j_aux, rs.df_k_aux), (None, None));
        for (kind, task, extra, needle) in [
            (
                "rimp2",
                "energy",
                "jk = \"RIJK\"\n",
                "[scf] jk: unknown value",
            ),
            (
                "rimp2",
                "energy",
                "jk_aux = \"cc-pvtz-jkfit\"\n",
                "only read with [scf] jk",
            ),
            (
                "rimp2",
                "energy",
                "jk = \"exact\"\njk_aux = \"cc-pvtz-jkfit\"\n",
                "only read",
            ),
            (
                "rimp2",
                "energy",
                "jk = \"rijk\"\njk_aux = \"none\"\n",
                "turns density fitting off",
            ),
            (
                "rimp2",
                "energy",
                "jk = \"rijk\"\nk_builder = \"link\"\n",
                "[scf] k_builder = \"link\" conflicts",
            ),
            (
                "rimp2",
                "energy",
                "jk = \"rijcosx\"\nk_builder = \"direct\"\n",
                "conflicts",
            ),
            (
                "rimp2",
                "energy",
                "jk = \"rijk\"\ndf_j_aux = \"def2-universal-jkfit\"\n",
                "df_j_aux / df_k_aux",
            ),
            (
                "oo-rimp2",
                "energy",
                "jk = \"rijcosx\"\n",
                "[scf] jk = \"rijcosx\" is refused here: orbital-optimised MP2 rebuilds",
            ),
            (
                "oo-rimp2",
                "optimize",
                "jk = \"rijcosx\"\n",
                "COSX exchange has no OO route",
            ),
            (
                "oo-rimp2",
                "energy",
                "df_j_aux = \"def2-universal-jkfit\"\n",
                "refused for method.kind = \"oo-rimp2\"",
            ),
            (
                "rimp2",
                "energy",
                "jk = \"rijk\"\ndf_increments = true\n",
                "df_increments cannot be combined with a fitted reference",
            ),
            (
                "rimp2",
                "energy",
                "jk = \"rijcosx\"\ndf_increments = true\n",
                "df_increments cannot be combined",
            ),
            (
                "rimp2",
                "energy",
                "jk = \"rijk\"\ndf_guess = true\n",
                "df_guess = true cannot be combined",
            ),
            ("rhf", "energy", "jk = \"rijk\"\n", "wired for task"),
            (
                "rhf",
                "energy",
                "jk_aux = \"cc-pvtz-jkfit\"\n",
                "wired for task",
            ),
            ("ccsd", "energy", "jk = \"rijk\"\n", "wired for task"),
            (
                "pdep-rpa",
                "frequencies",
                "jk = \"rijk\"\n",
                "wired for task",
            ),
            (
                "rimp2",
                "frequencies",
                "jk = \"rijcosx\"\n",
                "no COSX exchange response",
            ),
            ("mp2-v", "optimize", "jk = \"rijk\"\n", "wired for task"),
            (
                "att-rimp2",
                "optimize",
                "jk = \"rijcosx\"\n",
                "no COSX exchange response",
            ),
            (
                "scs-mp2",
                "optimize",
                "jk = \"rijcosx\"\n",
                "no COSX exchange response",
            ),
            (
                "rimp2",
                "optimize",
                "jk = \"rijcosx\"\n",
                "no COSX exchange response",
            ),
        ] {
            let e = choice(kind, task, extra).expect_err(extra);
            assert!(e.contains(needle), "{extra}: {e}");
        }
        assert!(choice("oo-rimp2", "energy", "jk = \"exact\"\n").is_ok());
        for task in ["energy", "optimize"] {
            let oo = choice("oo-rimp2", task, "jk = \"rijk\"\n")
                .unwrap()
                .unwrap();
            assert_eq!(oo.mode, ScfJkMode::RiJk, "{task}");
        }
        let rijk_opt = choice("rimp2", "optimize", "jk = \"rijk\"\n")
            .unwrap()
            .unwrap();
        assert_eq!(rijk_opt.mode, ScfJkMode::RiJk);
        assert_eq!(
            rijk_opt.aux.as_ref().map(ferric_scf::FitBasis::label),
            Some("def2-universal-jkfit")
        );
        let scs_opt = choice("scs-mp2", "optimize", "jk = \"rijk\"\n")
            .unwrap()
            .unwrap();
        assert_eq!(scs_opt.mode, ScfJkMode::RiJk);
        assert!(choice("rimp2", "energy", "jk = \"exact\"\ndf_increments = true\n").is_ok());
        assert!(choice("rimp2", "energy", "df_increments = true\n").is_ok());
        // The exact default leaves a named builder and df_increments free.
        assert!(choice("rs-mp2-rpa", "energy", "k_builder = \"link\"\n").is_ok());
        assert!(choice("rs-mp2-rpa", "energy", "df_increments = true\n").is_ok());
        let e = cfg(
            "rimp2",
            "energy",
            "[scf]\njk = \"rijk\"\ndf_increments = true\n",
        )
        .validate_cli_wired_keys()
        .unwrap_err();
        assert!(e.contains("cannot be combined"), "{e}");
        // Both OO-RI-MP2 solvers (closed shell, and the unrestricted one on an
        // open shell) follow an RI-JK reference.
        let mut open = cfg("oo-rimp2", "energy", "[scf]\njk = \"rijk\"\n");
        for mult in [1, 2] {
            open.molecule.multiplicity = mult;
            let r = open.validate_cli_wired_keys();
            assert!(r.is_ok(), "multiplicity {mult}: {r:?}");
        }
        let e = cfg(
            "rimp2",
            "energy",
            "[scf]\njk = \"rijk\"\nk_builder = \"link\"\n",
        )
        .validate_cli_wired_keys()
        .unwrap_err();
        assert!(
            e.contains("conflicts"),
            "load-time validation must refuse it: {e}"
        );
    }

    /// `[scf] relativistic` parses strictly, and runs energies only, for
    /// `X2C_KINDS`, without `[cell]`. Unset is accepted everywhere.
    #[test]
    fn scf_relativistic_is_strict_and_energy_only() {
        let rel = "[scf]\nrelativistic = \"x2c1e\"\n";
        for kind in X2C_KINDS {
            cfg(kind, "energy", rel).validate_cli_wired_keys().unwrap();
        }
        assert_eq!(
            cfg("rhf", "energy", rel).scf.relativistic_resolved(),
            Ok(Some(ferric_scf::x2c::Relativistic::X2c1e))
        );
        assert_eq!(
            cfg("rhf", "energy", "").scf.relativistic_resolved(),
            Ok(None)
        );
        let bad = cfg("rhf", "energy", "[scf]\nrelativistic = \"X2C\"\n");
        let e = bad.scf.validate().unwrap_err();
        assert!(
            e.starts_with("[scf] relativistic") && e.contains("x2c1e"),
            "{e}"
        );
        for task in ["optimize", "frequencies"] {
            let e = cfg("rhf", task, rel).validate_cli_wired_keys().unwrap_err();
            assert!(e.contains("no analytic nuclear derivative"), "{task}: {e}");
            cfg("rhf", task, "").validate_cli_wired_keys().unwrap();
        }
        for kind in ["oo-rimp2", "casscf", "nevpt2", "gw"] {
            let e = cfg(kind, "energy", rel)
                .validate_cli_wired_keys()
                .unwrap_err();
            assert!(e.contains("is wired for method.kind"), "{kind}: {e}");
        }
        let cell = format!(
            "{rel}[cell]\nlattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]\n"
        );
        let e = cfg("rhf", "energy", &cell)
            .validate_cli_wired_keys()
            .unwrap_err();
        assert!(e.contains("[cell]"), "{e}");
    }

    /// `[scf] df_j_aux = "exact"` used to reach `basis::bundled("exact")`
    /// and fail with "unknown bundled basis: exact", while Python `run_dft`
    /// read the same spelling as conventional J. If `df_*_aux_resolved` (or
    /// the ladder rung override) goes back to passing the string through,
    /// the `Some("")` assertions fail.
    #[test]
    fn scf_df_aux_uses_the_shared_opt_out_spellings() {
        let c = cfg(
            "rhf",
            "energy",
            "[scf]\ndf_j_aux = \"exact\"\ndf_k_aux = \"None\"\n\
             [[scf.ladder]]\ndf_j_aux = \"off\"\n",
        );
        use ferric_scf::options::AuxBasis;
        assert_eq!(c.scf.df_j_aux_resolved(), Ok(Some(AuxBasis::Off)));
        assert_eq!(c.scf.df_k_aux_resolved(), Ok(Some(AuxBasis::Off)));
        let rungs = c
            .scf
            .build_ladder(&ferric_scf::rhf::RhfConfig::default().with_df_j_aux(
                ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap(),
            ))
            .unwrap();
        assert_eq!(
            rungs[0]
                .config
                .df_j_aux
                .as_ref()
                .map(ferric_scf::options::AuxBasis::label),
            Some("")
        );
        // Anchors: a basis name and an omitted key are unchanged.
        let named = cfg(
            "rhf",
            "energy",
            "[scf]\ndf_j_aux = \"def2-universal-jkfit\"\n",
        );
        assert_eq!(
            named
                .scf
                .df_j_aux_resolved()
                .unwrap()
                .as_ref()
                .map(AuxBasis::label),
            Some("def2-universal-jkfit")
        );
        assert_eq!(cfg("rhf", "energy", "").scf.df_j_aux_resolved(), Ok(None));
        // An unknown name is now refused at the key, not at the first fit.
        let bad = cfg("rhf", "energy", "[scf]\ndf_j_aux = \"no-such-jkfit\"\n");
        assert!(bad
            .scf
            .df_j_aux_resolved()
            .unwrap_err()
            .contains("df_j_aux"));
    }

    /// Pre-fix the log printed `RI-JK via ` (empty) for `df_j_aux = ""`.
    /// Reverting `describe_jk_path` to the old `Some(aux) => "RI-JK via
    /// {aux}"` match fails the first two assertions; the last two pin the
    /// unchanged all-RI / all-exact lines.
    #[test]
    fn jk_log_line_names_what_is_actually_used() {
        let aux = Some("def2-universal-jkfit");
        assert_eq!(
            describe_jk_path(Some(""), aux, true),
            "exact J (four-centre), RI-K via def2-universal-jkfit"
        );
        assert_eq!(
            describe_jk_path(Some(""), Some(""), true),
            "exact 4-index (set [scf] df_j_aux/df_k_aux for RI-JK)"
        );
        // A pure functional builds no K, whatever df_k_aux names.
        assert_eq!(
            describe_jk_path(Some(""), aux, false),
            "exact J (four-centre); no K (pure functional)"
        );
        assert_eq!(
            describe_jk_path(aux, aux, true),
            "RI-JK via def2-universal-jkfit"
        );
        assert_eq!(
            describe_jk_path(None, None, true),
            "exact 4-index (set [scf] df_j_aux/df_k_aux for RI-JK)"
        );
    }

    /// The CLI kinds with no nuclear gradient (`ccd`, `ccsd(t)`, `drpa`)
    /// refuse `optimize`/`frequencies` in `validate_task_compat`, before any
    /// integral. Removing the `ENERGY_ONLY_KINDS` branch fails the
    /// `expect_err`s; the energy task and a gradient-capable kind are the
    /// reachability anchors.
    #[test]
    fn energy_only_kinds_refuse_gradient_tasks() {
        for kind in ["ccd", "ccsd(t)", "drpa"] {
            for task in ["optimize", "frequencies"] {
                let e = cfg(kind, task, "").validate_task_compat().expect_err(kind);
                assert!(
                    e.contains(&format!("\"{kind}\"")) && e.contains(task),
                    "{kind}/{task}: {e}"
                );
            }
            assert_eq!(cfg(kind, "energy", "").validate_task_compat(), Ok(()));
        }
        assert_eq!(cfg("rimp2", "optimize", "").validate_task_compat(), Ok(()));
    }

    /// Every kind the capability table gives no gradient refuses
    /// `optimize`/`frequencies` in `validate_route`, before the basis, and the
    /// message names the kinds that do have one; every kind it gives a
    /// gradient passes. Before the table, the kinds outside
    /// `ENERGY_ONLY_KINDS` reached `run_optimize` / `run_frequencies` first.
    #[test]
    fn capability_table_refuses_gradient_tasks_up_front() {
        use ferric_core::capability::{GRADIENT_KINDS, SUPPORTED_METHOD_KINDS};
        for kind in SUPPORTED_METHOD_KINDS {
            for task in ["optimize", "frequencies"] {
                let r = cfg(kind, task, "").validate_route(1);
                if GRADIENT_KINDS.contains(kind) {
                    assert_eq!(r, Ok(()), "{kind}/{task}");
                    continue;
                }
                let e = r.expect_err(kind);
                assert!(
                    e.contains("needs a method.kind with a nuclear gradient")
                        && e.contains(&format!("a nuclear gradient for method kind \"{kind}\""))
                        && e.contains("\"rimp2\"")
                        && e.contains(task),
                    "{kind}/{task}: {e}"
                );
            }
        }
    }

    /// `[mp2] linlccd_variant` is strict. Each accepted spelling is checked
    /// to map to its own variant (a parser that returned `Hh` for everything
    /// would pass a bare `is_ok`), and a bad value fails at LOAD (through
    /// `validate_loaded_values`), not after the SCF.
    #[test]
    fn linlccd_variant_parses_strictly() {
        use ferric_cc::linlccd::LadderVariant;
        let mp2 = |extra: &str| cfg("linlccd", "energy", &format!("[mp2]\n{extra}")).mp2;
        assert_eq!(mp2("").linlccd_variant(), Ok(LadderVariant::Hh));
        assert_eq!(
            mp2("linlccd_variant = \"hh\"").linlccd_variant(),
            Ok(LadderVariant::Hh)
        );
        assert_eq!(
            mp2("linlccd_variant = \"drivers-only\"").linlccd_variant(),
            Ok(LadderVariant::DriversOnly)
        );
        assert_eq!(
            mp2("linlccd_variant = \"full\"").linlccd_variant(),
            Ok(LadderVariant::Full)
        );
        for bad in ["HH", "drivers", "pp", ""] {
            let c = cfg(
                "linlccd",
                "energy",
                &format!("[mp2]\nlinlccd_variant = {bad:?}"),
            );
            let e = c.validate_loaded_values().expect_err(bad);
            assert!(
                e.contains("linlccd_variant") && e.contains("'drivers-only'"),
                "{e}"
            );
        }
    }

    /// `[mp2] linlccd_integrals` is strict, read by `linlccd` only, and the
    /// exact route reads no aux basis and has no `[local]` form.
    #[test]
    fn linlccd_integrals_parses_strictly_and_is_scoped() {
        use ferric_cc::linlccd::LinLccdIntegrals;
        let c = |kind: &str, mp2: &str| cfg(kind, "energy", &format!("[mp2]\n{mp2}"));
        assert_eq!(
            c("linlccd", "").mp2.linlccd_integrals(),
            Ok(LinLccdIntegrals::Ri)
        );
        for (s, want) in [
            ("ri", LinLccdIntegrals::Ri),
            ("exact", LinLccdIntegrals::Exact),
        ] {
            let k = c("linlccd", &format!("linlccd_integrals = {s:?}"));
            assert_eq!(k.mp2.linlccd_integrals(), Ok(want));
            assert_eq!(k.validate_local(), Ok(()));
        }
        for bad in ["RI", "df", "exact4c", ""] {
            let e = c("linlccd", &format!("linlccd_integrals = {bad:?}"))
                .validate_loaded_values()
                .expect_err(bad);
            assert!(
                e.contains("linlccd_integrals") && e.contains("'exact'"),
                "{e}"
            );
        }
        let e = c("rimp2", "linlccd_integrals = \"ri\"")
            .validate_local()
            .expect_err("linlccd_integrals on rimp2");
        assert!(
            e.contains("linlccd_integrals") && e.contains("\"rimp2\""),
            "{e}"
        );
        let e = c(
            "linlccd",
            "linlccd_integrals = \"exact\"\nauxbasis = \"cc-pvdz-ri\"",
        )
        .validate_local()
        .expect_err("auxbasis with the exact route");
        assert!(e.contains("auxbasis") && e.contains("no aux basis"), "{e}");
        let e = cfg(
            "linlccd",
            "energy",
            "[mp2]\nlinlccd_integrals = \"exact\"\n\
             [local]\nscheme = \"amplitude-threshold\"\neps = 1e-4",
        )
        .validate_local()
        .expect_err("[local] with the exact route");
        assert!(e.contains("exact") && e.contains("[local]"), "{e}");
    }

    /// `[local]` rules that do not depend on the kind: the scheme is strict,
    /// `eps` is REQUIRED with the amplitude threshold (no default), every
    /// other key is refused under `scheme = "none"`, values are range-checked,
    /// the sweep is sorted + de-duplicated, and the integral-direct knobs need
    /// `integral_direct = true`. Each refusal is its own case, so dropping
    /// any one check fails exactly the case that names it.
    /// The configs a local RI-MP2 run hands the library, built by the ONE
    /// builder the CLI and the Python binding share
    /// (`LocalModel::rimp2_configs`): with no map key they are the
    /// production maps of `DirectConfig::production`, the Fock screen at
    /// `DIRECT_FOCK_SCREEN_KAPPA`, λ-Boys at its default, no pair gate.
    /// The end-to-end CLI-vs-Python check is
    /// `crates/ferric-python/tests/test_cli_lmp2_direct_matches_python.py`.
    #[test]
    fn local_rimp2_configs_are_the_production_defaults() {
        use ferric_mp2::lmp2_direct::{DirectConfig, DIRECT_FOCK_SCREEN_KAPPA};
        let m = cfg(
            "rimp2",
            "energy",
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true",
        )
        .local_model()
        .unwrap()
        .unwrap();
        let (l, d) = m.rimp2_configs(3, Some(123));
        let d = d.expect("integral_direct = true builds the direct maps");
        let p = DirectConfig::production();
        assert_eq!(
            (
                d.aux_radius_bohr,
                d.virt_radius_bohr,
                d.ao_tail,
                d.schwarz_skip,
                d.batch_merge,
                d.virt_schwarz_kappa,
                d.scratch_budget_bytes,
                d.slab_budget_bytes,
                d.eri3_pass,
                d.pair_skip,
                d.exact_gate,
            ),
            (
                p.aux_radius_bohr,
                p.virt_radius_bohr,
                p.ao_tail,
                p.schwarz_skip,
                p.batch_merge,
                p.virt_schwarz_kappa,
                p.scratch_budget_bytes,
                p.slab_budget_bytes,
                p.eri3_pass,
                p.pair_skip,
                p.exact_gate,
            )
        );
        // The production values themselves (a change here is a model change).
        assert_eq!(
            (
                p.aux_radius_bohr,
                p.virt_radius_bohr,
                p.ao_tail,
                p.schwarz_skip,
                p.batch_merge,
                p.eri3_pass,
            ),
            (
                10.0,
                Some(20.0),
                1e-4,
                1e-5,
                1,
                ferric_mp2::lmp2_direct::Eri3Pass::AuxMajor
            )
        );
        // No drift, field for field: a keyless `[local]` section resolves to
        // the library's production configs exactly. Debug covers every field,
        // so a field added later is compared without touching this test.
        let lib =
            ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config::production_direct(1e-4, 3, Some(123));
        assert_eq!(format!("{l:?}"), format!("{lib:?}"));
        assert_eq!(format!("{d:?}"), format!("{p:?}"));
        assert_eq!(l.eps, 1e-4);
        assert_eq!(l.frozen_core, 3);
        assert_eq!(l.eri3_budget_bytes, Some(123));
        assert_eq!(l.fock_screen, Some(DIRECT_FOCK_SCREEN_KAPPA));
        assert_eq!(l.lambda_boys, ferric_mo::boys::LAMBDA_BOYS_DEFAULT);
        assert_eq!(l.pair_gate_cal, Some(40.0));
        assert!(!l.compute_reference);
        // In-core: no maps, the same Fock screen (a model knob, not a map).
        let m = cfg(
            "rimp2",
            "energy",
            "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4",
        )
        .local_model()
        .unwrap()
        .unwrap();
        let (l, d) = m.rimp2_configs(0, None);
        assert!(d.is_none());
        assert_eq!(l.fock_screen, Some(DIRECT_FOCK_SCREEN_KAPPA));
        assert_eq!(l.lambda_boys, ferric_mo::boys::LAMBDA_BOYS_DEFAULT);
    }

    #[test]
    fn local_eri3_pass_resolution_is_strict() {
        let model = |body: &str| cfg("drpa", "energy", &format!("[local]\n{body}")).local_model();
        // eri3_pass: aux-major by default (batch_merge 1); an explicit
        // batch_merge > 1 with it is a hard error naming eri3_pass = "batches";
        // picking batches defaults batch_merge to 4.
        {
            use ferric_mp2::lmp2_direct::Eri3Pass;
            let pre = "scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n";
            for extra in [
                "batch_merge = 4",
                "eri3_pass = \"aux-major\"\nbatch_merge = 2",
            ] {
                let e = model(&format!("{pre}{extra}")).unwrap_err();
                assert!(e.contains("eri3_pass = \"batches\""), "{extra}: {e}");
            }
            let d = |extra: &str| {
                model(&format!("{pre}{extra}"))
                    .unwrap()
                    .unwrap()
                    .direct
                    .unwrap()
            };
            let a = d("eri3_pass = \"aux-major\"\nbatch_merge = 1");
            assert_eq!((a.eri3_pass, a.batch_merge), (Eri3Pass::AuxMajor, 1));
            let b = d("eri3_pass = \"batches\"");
            assert_eq!((b.eri3_pass, b.batch_merge), (Eri3Pass::Batches, 4));
            let b2 = d("eri3_pass = \"batches\"\nbatch_merge = 2");
            assert_eq!((b2.eri3_pass, b2.batch_merge), (Eri3Pass::Batches, 2));
        }
    }

    #[test]
    fn local_section_values_are_strict() {
        let model = |body: &str| cfg("drpa", "energy", &format!("[local]\n{body}")).local_model();
        // exact: absent section, empty section, explicit none
        assert_eq!(cfg("drpa", "energy", "").local_model(), Ok(None));
        assert_eq!(model(""), Ok(None));
        assert_eq!(model("scheme = \"none\""), Ok(None));
        // strict scheme
        let e = model("scheme = \"amplitude_threshold\"").unwrap_err();
        assert!(
            e.contains("\"amplitude-threshold\"") && e.contains("\"none\""),
            "{e}"
        );
        let e = model("scheme = \"dlpno\"").unwrap_err();
        assert!(e.contains("dlpno"), "{e}");
        // eps required, no default
        let e = model("scheme = \"amplitude-threshold\"").unwrap_err();
        assert!(
            e.contains("requires eps") && e.contains("no default"),
            "{e}"
        );
        // 1e-4 loses tens of mEh on a chain of 16 carbons: not a value to name
        assert!(!e.contains("1e-4") && e.contains("compare"), "{e}");
        // eps = 0 is allowed (the exactness anchor)
        let m = model("scheme = \"amplitude-threshold\"\neps = 0.0")
            .unwrap()
            .unwrap();
        assert_eq!((m.eps, m.is_sweep, m.reference), (vec![0.0], false, false));
        let m = model("scheme = \"amplitude-threshold\"\neps = 1e-4\nreference = true")
            .unwrap()
            .unwrap();
        assert_eq!((m.eps, m.reference), (vec![1e-4], true));
        for bad in ["-1e-4", "inf", "nan"] {
            let e = model(&format!("scheme = \"amplitude-threshold\"\neps = {bad}")).unwrap_err();
            assert!(e.contains("eps must be finite and >= 0"), "{bad}: {e}");
        }
        // sweep: sorted, de-duplicated, validated, exclusive with eps
        let m = model("scheme = \"amplitude-threshold\"\neps_sweep = [1e-3, 0.0, 1e-3, 1e-4]")
            .unwrap()
            .unwrap();
        assert_eq!((m.eps, m.is_sweep), (vec![0.0, 1e-4, 1e-3], true));
        for bad in ["[]", "[1e-4, nan]", "[-1e-4]"] {
            assert!(
                model(&format!(
                    "scheme = \"amplitude-threshold\"\neps_sweep = {bad}"
                ))
                .is_err(),
                "{bad}"
            );
        }
        let e =
            model("scheme = \"amplitude-threshold\"\neps = 1e-4\neps_sweep = [1e-4]").unwrap_err();
        assert!(e.contains("mutually exclusive"), "{e}");
        // every key is refused under scheme = "none" (and with no scheme)
        for (key, val) in [
            ("eps", "1e-4"),
            ("eps_sweep", "[1e-4]"),
            ("reference", "true"),
            ("reference", "false"),
            ("integral_direct", "true"),
            ("aux_radius", "10.0"),
            ("gate_cal", "0.7"),
        ] {
            for scheme in ["scheme = \"none\"\n", ""] {
                let e = model(&format!("{scheme}{key} = {val}")).unwrap_err();
                assert!(
                    e.contains(key) && e.contains("scheme = \"none\""),
                    "{key} under none: {e}"
                );
            }
        }
        // direct knobs need integral_direct = true
        for (key, val) in [
            ("aux_radius", "10.0"),
            ("virt_radius", "12.0"),
            ("ao_tail", "1e-3"),
            ("schwarz_skip", "1e-5"),
            ("batch_merge", "4"),
            ("eri3_pass", "\"batches\""),
            ("gate_cal", "0.7"),
            ("virt_schwarz_kappa", "1.0"),
        ] {
            for direct in ["", "integral_direct = false\n"] {
                let e = model(&format!(
                    "scheme = \"amplitude-threshold\"\neps = 1e-4\n{direct}{key} = {val}"
                ))
                .unwrap_err();
                assert!(e.contains("integral_direct = true"), "{key}: {e}");
            }
        }
        // direct defaults are the measured production values; values checked
        let m = model("scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true")
            .unwrap()
            .unwrap();
        assert_eq!(
            m.direct,
            Some(LocalDirectKnobs {
                aux_radius: 10.0,
                virt_radius: 20.0,
                ao_tail: 1e-4,
                schwarz_skip: 1e-5,
                batch_merge: 1,
                eri3_pass: ferric_mp2::lmp2_direct::Eri3Pass::AuxMajor,
                gate_cal: Some(40.0),
                virt_schwarz_kappa: None,
                pair_skip: ferric_mp2::lmp2_direct::PairSkip::Auto,
                exact_gate: false,
            })
        );
        // the pair gate: a number, whole or not, or off by name
        for (val, cal) in [("\"off\"", None), ("40", Some(40.0)), ("5.6", Some(5.6))] {
            let m = model(&format!(
                "scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\ngate_cal = {val}"
            ));
            assert_eq!(m.unwrap().unwrap().direct.unwrap().gate_cal, cal);
        }
        // The Fock screen is on by default on both paths; fock_screen = false
        // turns it off on either; a non-bool is a type error.
        let kappa = Some(ferric_mp2::lmp2_amplitude::FOCK_SCREEN_KAPPA_DEFAULT);
        assert_eq!(m.fock_screen, kappa);
        for direct in ["", "integral_direct = true\n"] {
            let on = model(&format!(
                "scheme = \"amplitude-threshold\"\neps = 1e-4\n{direct}"
            ))
            .unwrap()
            .unwrap();
            assert_eq!(on.fock_screen, kappa, "{direct:?}");
            let off = model(&format!(
                "scheme = \"amplitude-threshold\"\neps = 1e-4\n{direct}fock_screen = false"
            ))
            .unwrap()
            .unwrap();
            assert_eq!(off.fock_screen, None, "{direct:?}");
        }
        // virt_schwarz_kappa bounds the plain mask only: refused under the
        // Fock screen, accepted with it off
        let base = "scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n\
                    virt_schwarz_kappa = 1.0\n";
        let e = model(base).unwrap_err();
        assert!(e.contains("fock_screen = false"), "{e}");
        let off = model(&format!("{base}fock_screen = false"))
            .unwrap()
            .unwrap();
        assert_eq!(off.direct.unwrap().virt_schwarz_kappa, Some(1.0));
        for bad in ["fock_screen = 1.0", "fock_screen = \"off\""] {
            let src = format!(
                "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"rimp2\"\ntask = \"energy\"\n[local]\n\
                 scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n{bad}"
            );
            assert!(toml::from_str::<Config>(&src).is_err(), "{bad}");
        }
        for bad in [
            "aux_radius = 0.0",
            "virt_radius = -1.0",
            "ao_tail = -1e-3",
            "schwarz_skip = nan",
            "batch_merge = 0",
            "eri3_pass = \"batches\"\nbatch_merge = 0",
            "eri3_pass = \"Batches\"",
            "eri3_pass = \"aux_major\"",
            "gate_cal = 0.0",
            "gate_cal = \"none\"",
            "virt_schwarz_kappa = -1.0",
        ] {
            assert!(
                model(&format!(
                    "scheme = \"amplitude-threshold\"\neps = 1e-4\nintegral_direct = true\n{bad}"
                ))
                .is_err(),
                "{bad}"
            );
        }
        // virtual_space: dense by default, strict selector, thresholds only
        // with "local", refused under scheme = "none"
        use ferric_mp2::vvhv_local::{LocalVvhvConfig, VirtualSpace};
        let at = "scheme = \"amplitude-threshold\"\neps = 1e-4\n";
        assert_eq!(
            model(at).unwrap().unwrap().virtual_space,
            VirtualSpace::Dense
        );
        assert_eq!(
            model(&format!("{at}virtual_space = \"dense\""))
                .unwrap()
                .unwrap()
                .virtual_space,
            VirtualSpace::Dense
        );
        assert_eq!(
            model(&format!("{at}virtual_space = \"local\""))
                .unwrap()
                .unwrap()
                .virtual_space,
            VirtualSpace::Local(LocalVvhvConfig::default())
        );
        assert_eq!(
            model(&format!(
                "{at}virtual_space = \"local\"\nvirtual_tau = 0.0\nvirtual_tau_loose = 0.0\n\
                 virtual_solve_radius = 1e6\nvirtual_boys_tau = 0.0"
            ))
            .unwrap()
            .unwrap()
            .virtual_space,
            VirtualSpace::Local(LocalVvhvConfig {
                tau: 0.0,
                tau_loose: 0.0,
                solve_radius_bohr: Some(1e6),
                boys_tau: 0.0,
                ..LocalVvhvConfig::default()
            })
        );
        for bad in ["\"Local\"", "\"sparse\"", "\"\""] {
            let e = model(&format!("{at}virtual_space = {bad}")).unwrap_err();
            assert!(e.contains("virtual_space"), "{bad}: {e}");
        }
        for (key, val) in [
            ("virtual_tau", "1e-9"),
            ("virtual_tau_loose", "1e-6"),
            ("virtual_solve_radius", "30.0"),
            ("virtual_boys_tau", "1e-8"),
        ] {
            for vs in ["", "virtual_space = \"dense\"\n"] {
                let e = model(&format!("{at}{vs}{key} = {val}")).unwrap_err();
                assert!(e.contains("virtual_space = \"local\""), "{key}: {e}");
            }
            for scheme in ["scheme = \"none\"\n", ""] {
                let e = model(&format!("{scheme}{key} = {val}")).unwrap_err();
                assert!(e.contains(key) && e.contains("scheme = \"none\""), "{e}");
            }
        }
        for bad in [
            "virtual_tau = -1e-9",
            "virtual_tau_loose = nan",
            "virtual_solve_radius = 0.0",
            "virtual_boys_tau = inf",
        ] {
            assert!(
                model(&format!("{at}virtual_space = \"local\"\n{bad}")).is_err(),
                "{bad}"
            );
        }
        let e = model("virtual_space = \"local\"").unwrap_err();
        assert!(e.contains("virtual_space"), "{e}");
        // a typo'd [local] key is a parse error
        let src = "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\n\
                   kind = \"drpa\"\n[local]\nscheme = \"amplitude-threshold\"\nepsilon = 1e-4\n";
        let e = toml::from_str::<Config>(src)
            .err()
            .expect("typo must not parse");
        assert!(e.to_string().contains("epsilon"), "{e}");
    }

    /// `[local]` on `rs-mp2-rpa` reads eps and `cg_energy_target` from the
    /// shared model, requires an explicit eps, and refuses every key the
    /// route cannot honour BY NAME: the MP2-only direct/virtual/lambda/fock
    /// keys, the terf split, a canonical reference, a sweep, and open shell.
    #[test]
    fn local_rs_mp2_rpa_takes_eps_and_refuses_what_it_cannot_mask() {
        let at = "[local]\nscheme = \"amplitude-threshold\"\n";
        let run = |mp2: &str, local: &str| {
            let body = format!("{mp2}{at}{local}");
            cfg("rs-mp2-rpa", "energy", &body).validate_local()
        };
        run("", "eps = 1e-4\n").unwrap();
        run(
            "[mp2]\nomega = 0.42\nformulation = \"mixed-rings\"\n",
            "eps = 0.0\n",
        )
        .unwrap();
        run("", "eps = 1e-4\ncg_energy_target = \"strict\"\n").unwrap();
        run("", "eps = 1e-4\nlambda_boys = 0.5\n").unwrap();
        let e = run("", "").unwrap_err();
        assert!(e.contains("requires eps"), "{e}");
        for (mp2, local, key) in [
            (
                "",
                "eps = 1e-4\nintegral_direct = true\n",
                "integral_direct",
            ),
            (
                "",
                "eps = 1e-4\nvirtual_space = \"local\"\n",
                "virtual_space",
            ),
            ("", "eps_sweep = [1e-3, 1e-4]\n", "eps_sweep"),
            ("", "eps = 1e-4\nreference = true\n", "reference"),
            (
                "[mp2]\nattenuator = \"terf\"\n",
                "eps = 1e-4\n",
                "attenuator",
            ),
            ("[mp2]\nr0 = 1.6\n", "eps = 1e-4\n", "r0"),
            ("[mp2]\nterf_omega = 0.4\n", "eps = 1e-4\n", "terf_omega"),
            (
                "[mp2]\nlr_aux_threshold = 1e-2\n",
                "eps = 1e-4\n",
                "lr_aux_threshold",
            ),
            (
                "[mp2]\nomega_scan = [0.3, 0.4]\n",
                "eps = 1e-4\n",
                "omega_scan",
            ),
            (
                "[mp2]\nformulations = [\"lr-rings\"]\n",
                "eps = 1e-4\n",
                "formulations",
            ),
        ] {
            let e = run(mp2, local).expect_err(key);
            assert!(e.contains(key), "{key}: {e}");
        }
        // attenuator = "erf" is the default spelled out, not a terf request
        run("[mp2]\nattenuator = \"erf\"\n", "eps = 1e-4\n").unwrap();
        let open = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\nmultiplicity = 3\n\
             [basis]\nname = \"sto-3g\"\n[method]\nkind = \"rs-mp2-rpa\"\ntask = \"energy\"\n\
             {at}eps = 1e-4\n"
        );
        let e = toml::from_str::<Config>(&open)
            .unwrap()
            .validate_local()
            .unwrap_err();
        assert!(e.contains("closed-shell only"), "{e}");
    }

    /// `subtraction = "matched"` takes both splits, one point and the
    /// frequency grid of its exact ring, and is never on unless named.
    #[test]
    fn matched_subtraction_is_named_and_refuses_what_it_does_not_read() {
        let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
        let on = "subtraction = \"matched\"\n";
        let make = |kind: &str, mp2: &str, l: &str| cfg(kind, "energy", &format!("{mp2}{at}{l}"));
        let model = |mp2: &str, l: &str| {
            let c = make("rs-mp2-rpa", mp2, l);
            c.validate_local().unwrap();
            c.local_model().unwrap().unwrap().matched
        };
        assert_eq!(model("", ""), None);
        assert_eq!(model("", "subtraction = \"per-range\"\n"), None);
        let m = model("", on).unwrap();
        let ratio = ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
        assert_eq!((m.eps, m.switch_ratio), (1e-4, ratio));
        assert_eq!(m.lambda_boys, ferric_mo::boys::LAMBDA_BOYS_DEFAULT);
        assert_eq!(m.localization, ferric_mo::localize::OccupiedScheme::Boys);
        let ibo = model("", &format!("{on}localization = \"ibo\"\n")).unwrap();
        assert_eq!(ibo.localization, ferric_mo::localize::OccupiedScheme::Ibo);
        assert_eq!(ibo.lambda_boys, 0.0);
        let terf = "[mp2]\nattenuator = \"terf\"\nr0 = 0.73\nterf_omega = 0.9\n";
        let m = model(terf, &format!("{on}switch_ratio = 5.0\n")).unwrap();
        assert_eq!(m.switch_ratio, 5.0);
        // 1 is the sharp mask, as in every local kind
        let m = model("", &format!("{on}switch_ratio = 1.0\nlambda_boys = 0.0\n")).unwrap();
        assert_eq!((m.switch_ratio, m.lambda_boys), (1.0, 0.0));
        // the matched mask has no Fock screen
        assert!(model("", &format!("{on}fock_screen = false\n")).is_some());
        // the ring is the exact one, on the [rpa] grid
        let c = make("rs-mp2-rpa", "[rpa]\nn_quad = 24\n", on);
        key_table::check_section(&c, "rpa").unwrap();
        let c = make("rs-mp2-rpa", "[rpa]\nn_quad = 24\n", "");
        assert!(key_table::check_section(&c, "rpa").is_err());

        let refused = |mp2: &str, l: &str, key: &str| {
            let e = make("rs-mp2-rpa", mp2, l).validate_local().expect_err(key);
            assert!(e.contains(key), "{key}: {e}");
        };
        refused("", &format!("{on}switch_ratio = 0.5\n"), "switch_ratio");
        refused("", &format!("{on}fock_screen = true\n"), "fock_screen");
        refused("", &format!("{on}reference = true\n"), "reference");
        refused("[mp2]\nlr_aux_threshold = 1e-6\n", on, "lr_aux_threshold");
        let fit = "[mp2]\nlr_aux_threshold = 1e-6\nlr_local_fit = [5.0, 7.0]\n";
        refused(fit, on, "lr_local_fit");
        refused(
            "",
            &format!("{on}cg_energy_target = 1e-8\n"),
            "cg_energy_target",
        );
        refused("", "subtraction = \"both\"\n", "unknown subtraction");
        refused("[mp2]\nformulation = \"mixed-rings\"\n", on, "mixed-rings");
        refused("[mp2]\nrings = \"all\"\n", on, "rings");
        refused("[mp2]\nomega_scan = [0.3, 0.4]\n", on, "omega_scan");
        refused(
            "[mp2]\nattenuator = \"terf\"\nr0_sweep = [1.0]\n",
            on,
            "r0_sweep",
        );
        for kind in ["rimp2", "drpa"] {
            let e = make(kind, "", on).validate_local().unwrap_err();
            assert!(e.contains("subtraction"), "{kind}: {e}");
        }
    }

    /// Every local kind reads `[local] switch_ratio`: 2 by default, 1 is the
    /// sharp mask. A width below 1 or not finite is refused, and so is the key
    /// without a scheme.
    #[test]
    fn switch_ratio_is_the_width_of_every_local_kind() {
        let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
        for kind in ["rimp2", "drpa", "rs-mp2-rpa"] {
            let ratio = |l: &str| {
                let c = cfg(kind, "energy", &format!("{at}{l}"));
                c.validate_local()?;
                Ok::<_, String>(c.local_model()?.unwrap().switch_ratio)
            };
            let default = ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
            assert_eq!(ratio("").unwrap(), default, "{kind}");
            assert_eq!(ratio("switch_ratio = 1.0\n").unwrap(), 1.0, "{kind}");
            for bad in ["0.9", "nan", "inf"] {
                let e = ratio(&format!("switch_ratio = {bad}\n")).unwrap_err();
                assert!(e.contains("switch_ratio"), "{kind} {bad}: {e}");
            }
            let c = cfg(kind, "energy", "[local]\nswitch_ratio = 2.0\n");
            let e = c.validate_local().unwrap_err();
            // one key, named once and in the singular
            assert!(e.contains("[local] switch_ratio set with"), "{kind}: {e}");
            assert!(e.ends_with("or remove the key"), "{kind}: {e}");
        }
    }

    /// `[local]` rules that depend on the kind/task/molecule, and the `[mp2]`
    /// keys the local paths do not read. Each refusal is its own case.
    #[test]
    fn unread_mp2_keys_are_refused_even_when_non_finite() {
        // serde_json maps a non-finite f64 to null, which once made
        // `omega = nan` look unset and slip past the refusal.
        for value in ["0.4", "nan", "inf", "-inf"] {
            let body = format!("[mp2]\nomega = {value}\n");
            assert_eq!(
                cfg("drpa", "energy", &body).mp2.set_keys(),
                vec!["omega".to_string()],
                "{value}"
            );
            let e = cfg("drpa", "energy", &body)
                .validate_task_compat()
                .expect_err(value);
            assert!(e.contains("omega"), "{value}: {e}");
        }
        assert!(cfg("drpa", "energy", "").mp2.set_keys().is_empty());
    }

    /// `[local] lambda_boys`: default 10 on every local kind, 0 accepted (plain
    /// Boys), negative / non-finite refused, refused under scheme = "none".
    #[test]
    fn local_lambda_boys_is_strict_and_read_by_every_local_kind() {
        let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
        let model =
            |kind: &str, extra: &str| cfg(kind, "energy", &format!("{at}{extra}")).local_model();
        let lam = |m: Result<Option<LocalModel>, String>| m.unwrap().unwrap().lambda_boys;
        assert_eq!(
            lam(model("rimp2", "")),
            ferric_mo::boys::LAMBDA_BOYS_DEFAULT
        );
        assert_eq!(lam(model("rimp2", "lambda_boys = 0.0\n")), 0.0);
        assert_eq!(lam(model("rimp2", "lambda_boys = 3.5\n")), 3.5);
        // another scheme: lambda_boys is Boys' own, so unset means 0
        let ibo = "localization = \"ibo\"\n";
        for kind in ["rimp2", "drpa", "linlccd"] {
            let m = model(kind, ibo).unwrap().unwrap();
            assert_eq!(m.localization, ferric_mo::localize::OccupiedScheme::Ibo);
            assert_eq!(m.lambda_boys, 0.0);
        }
        let e = model("rimp2", &format!("{ibo}lambda_boys = 3.5\n")).unwrap_err();
        assert!(e.contains("lambda_boys") && e.contains("boys"), "{e}");
        let e = model("rimp2", "localization = \"bogus\"\n").unwrap_err();
        assert!(e.contains("unknown localization"), "{e}");
        for bad in ["-1.0", "nan", "inf"] {
            let e = model("rimp2", &format!("lambda_boys = {bad}\n")).unwrap_err();
            assert!(
                e.contains("lambda_boys") && e.contains(">= 0"),
                "{bad}: {e}"
            );
        }
        let e = cfg(
            "rimp2",
            "energy",
            "[local]\nscheme = \"none\"\nlambda_boys = 10.0\n",
        )
        .local_model()
        .unwrap_err();
        assert!(
            e.contains("lambda_boys") && e.contains("scheme = \"none\""),
            "{e}"
        );
        let ok = |kind: &str| {
            cfg(kind, "energy", &format!("{at}lambda_boys = 10.0\n")).validate_task_compat()
        };
        for kind in ["rimp2", "opmp3", "drpa", "linlccd", "rs-mp2-rpa"] {
            assert_eq!(ok(kind), Ok(()), "{kind}");
            let default = lam(model(kind, ""));
            assert_eq!(default, ferric_mo::boys::LAMBDA_BOYS_DEFAULT, "{kind}");
            assert_eq!(lam(model(kind, "lambda_boys = 0.0\n")), 0.0, "{kind}");
        }
    }

    /// `[local] cg_energy_target` is the stopping rule of the local-MP2 PCG:
    /// omitted, the 1e-7 Ha energy target (the library default); an energy
    /// or `"strict"` reaches the library config unchanged; a non-positive or
    /// non-finite energy, any other word, a boolean, the exact method, and
    /// every non-MP2 kind refuse it.
    #[test]
    fn local_cg_energy_target_defaults_to_1e7_takes_strict_and_is_mp2_only() {
        use ferric_mp2::lmp2_amplitude::{CgEnergyTarget, LMP2_CG_ENERGY_TARGET_DEFAULT};
        let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
        let model =
            |kind: &str, extra: &str| cfg(kind, "energy", &format!("{at}{extra}")).local_model();
        let lib = |m: Result<Option<LocalModel>, String>| {
            m.unwrap()
                .unwrap()
                .rimp2_configs(0, None)
                .0
                .cg_energy_target
        };
        assert_eq!(
            lib(model("rimp2", "")),
            CgEnergyTarget::Ha(LMP2_CG_ENERGY_TARGET_DEFAULT)
        );
        assert_eq!(LMP2_CG_ENERGY_TARGET_DEFAULT, 1e-7);
        assert_eq!(
            lib(model("rimp2", "cg_energy_target = 1e-8\n")),
            CgEnergyTarget::Ha(1e-8)
        );
        assert_eq!(
            lib(model("rimp2", "cg_energy_target = \"strict\"\n")),
            CgEnergyTarget::Strict
        );
        for bad in ["0.0", "-1e-7", "nan", "inf"] {
            let e = model("rimp2", &format!("cg_energy_target = {bad}\n")).unwrap_err();
            assert!(
                e.contains("cg_energy_target") && e.contains("> 0") && e.contains("strict"),
                "{bad}: {e}"
            );
        }
        let e = model("rimp2", "cg_energy_target = \"loose\"\n").unwrap_err();
        assert!(
            e.contains("unknown value \"loose\"") && e.contains("strict"),
            "{e}"
        );
        let src = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"rimp2\"\ntask = \"energy\"\n{at}cg_energy_target = true\n"
        );
        assert!(
            toml::from_str::<Config>(&src).is_err(),
            "a boolean is not a target"
        );
        for set in ["1e-7", "\"strict\""] {
            let e = cfg(
                "rimp2",
                "energy",
                &format!("[local]\nscheme = \"none\"\ncg_energy_target = {set}\n"),
            )
            .local_model()
            .unwrap_err();
            assert!(
                e.contains("cg_energy_target") && e.contains("scheme = \"none\""),
                "{e}"
            );
            let ok = |kind: &str| {
                cfg(kind, "energy", &format!("{at}cg_energy_target = {set}\n"))
                    .validate_task_compat()
            };
            assert_eq!(ok("rimp2"), Ok(()));
            for kind in ["drpa", "linlccd", "opmp3"] {
                let e = ok(kind).expect_err(kind);
                assert!(
                    e.contains("cg_energy_target") && e.contains("\"rimp2\" or \"att-rimp2\""),
                    "{e}"
                );
            }
        }
    }

    /// `[local] fock_screen` is read by every local kind, and by rimp2 also with
    /// integral_direct.
    #[test]
    fn local_fock_screen_applies_to_every_local_kind() {
        let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
        let ok = |kind: &str, extra: &str| {
            cfg(kind, "energy", &format!("{at}{extra}fock_screen = false\n")).validate_task_compat()
        };
        assert_eq!(ok("rimp2", "integral_direct = true\n"), Ok(()));
        for kind in ["rimp2", "opmp3", "drpa", "linlccd", "rs-mp2-rpa"] {
            assert_eq!(ok(kind, ""), Ok(()), "{kind}");
        }
    }

    #[test]
    fn local_section_kind_rules() {
        let at = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n";
        let ok = |kind: &str, extra: &str| cfg(kind, "energy", extra).validate_task_compat();
        // the three kinds accept the scheme
        for kind in ["rimp2", "drpa", "linlccd"] {
            assert_eq!(ok(kind, at), Ok(()), "{kind}");
        }
        // [local] on any other kind, even scheme = "none"
        for kind in ["rhf", "ccsd", "pdep-rpa", "oo-rimp2", "scs-mp2"] {
            for body in [at, "[local]\nscheme = \"none\"\n"] {
                let e = ok(kind, body).expect_err(kind);
                assert!(e.contains("[local] applies to") && e.contains(kind), "{e}");
            }
        }
        // eps_sweep: drpa only
        let sweep = "[local]\nscheme = \"amplitude-threshold\"\neps_sweep = [1e-4, 1e-3]\n";
        assert_eq!(ok("drpa", sweep), Ok(()));
        for kind in ["rimp2", "linlccd"] {
            let e = ok(kind, sweep).expect_err(kind);
            assert!(e.contains("eps_sweep") && e.contains("drpa"), "{e}");
        }
        // integral_direct: rimp2 only (true or false)
        for flag in ["true", "false"] {
            let direct = format!("{at}integral_direct = {flag}\n");
            assert_eq!(ok("rimp2", &direct), Ok(()));
            for kind in ["drpa", "linlccd"] {
                let e = ok(kind, &direct).expect_err(kind);
                assert!(e.contains("integral_direct") && e.contains("rimp2"), "{e}");
            }
        }
        // virtual_space: rimp2 / att-rimp2 only (drpa / linlccd always dense)
        for vs in ["dense", "local"] {
            let body = format!("{at}virtual_space = \"{vs}\"\n");
            assert_eq!(ok("rimp2", &body), Ok(()));
            for kind in ["drpa", "linlccd"] {
                let e = ok(kind, &body).expect_err(kind);
                assert!(e.contains("virtual_space") && e.contains("rimp2"), "{e}");
            }
        }
        // local is energy-only
        for task in ["optimize", "frequencies"] {
            let e = cfg("rimp2", task, at)
                .validate_task_compat()
                .expect_err(task);
            assert!(
                e.contains("task = \"energy\" only") && e.contains(task),
                "{e}"
            );
            assert_eq!(cfg("rimp2", task, "").validate_task_compat(), Ok(()));
        }
        // local is closed-shell only
        let open = cfg("rimp2", "energy", at);
        let open = Config {
            molecule: MoleculeCfg {
                multiplicity: 3,
                ..open.molecule
            },
            ..open
        };
        let e = open.validate_task_compat().unwrap_err();
        assert!(
            e.contains("closed-shell only") && e.contains("multiplicity = 3"),
            "{e}"
        );
        // [mp2] keys the local rimp2 does not read
        let e = ok("rimp2", &format!("{at}[mp2]\nkappa = 1.45\n")).unwrap_err();
        assert!(e.contains("kappa") && e.contains("without [local]"), "{e}");
        assert_eq!(ok("rimp2", "[mp2]\nkappa = 1.45\n"), Ok(()));
        let e = ok("rimp2", &format!("{at}[mp2]\nc_os = 1.2\n")).unwrap_err();
        assert!(e.contains("c_os"), "{e}");
        assert_eq!(
            ok(
                "rimp2",
                &format!("{at}[mp2]\nauxbasis = \"cc-pvdz-ri\"\nfrozen_core = 1\n")
            ),
            Ok(())
        );
        // drpa and linlccd, exact or local
        for kind in ["drpa", "linlccd"] {
            for body in ["", at] {
                let e = ok(kind, &format!("{body}[mp2]\nomega = 0.4\n")).expect_err(kind);
                assert!(e.contains("omega"), "{kind}: {e}");
            }
        }
        // linlccd_variant: linlccd only (exact and local)
        let v = "[mp2]\nlinlccd_variant = \"full\"\n";
        assert_eq!(ok("linlccd", v), Ok(()));
        assert_eq!(ok("linlccd", &format!("{at}{v}")), Ok(()));
        for kind in ["drpa", "rimp2"] {
            let e = ok(kind, v).expect_err(kind);
            assert!(e.contains("linlccd_variant"), "{e}");
        }
    }

    /// Pre-fix, `k_builder = "cosx"` + optimize ran silently, pairing COSX
    /// energies with an exact-exchange gradient. Reverting the cosx branch of
    /// `validate_task_compat` fails the `expect_err`s; the `Ok` cases pin
    /// that COSX energies and exact-exchange gradients are both still allowed.
    /// COSX gradient tasks are admitted exactly for the SCF kinds whose
    /// library gradient differentiates COSX, and refused for the rest.
    #[test]
    fn cosx_gradient_tasks_are_admitted_only_where_a_cosx_gradient_exists() {
        let cosx = "[scf]\nk_builder = \"cosx\"\n";
        for task in ["optimize", "frequencies"] {
            let e = cfg("rimp2", task, cosx)
                .validate_task_compat()
                .expect_err(task);
            assert!(e.contains("cosx") && e.contains(task), "{e}");
            for kind in ["rhf", "uhf", "rohf", "ksdft"] {
                assert_eq!(
                    cfg(kind, task, cosx).validate_task_compat(),
                    Ok(()),
                    "{kind}"
                );
            }
        }
        assert_eq!(cfg("rhf", "energy", cosx).validate_task_compat(), Ok(()));
        for kb in ["direct", "link"] {
            let extra = format!("[scf]\nk_builder = \"{kb}\"\n");
            assert_eq!(
                cfg("rhf", "optimize", &extra).validate_task_compat(),
                Ok(())
            );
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

// ---------------------------------------------------------------------------
// [cell]: periodic systems (the ferric-pbc drivers)
// ---------------------------------------------------------------------------

/// Ångström -> Bohr: the factor ferric-core's XYZ parser uses, so a lattice
/// given in Å and the atoms read from the XYZ are converted identically.
pub const ANGSTROM_TO_BOHR: f64 = ferric_core::units::ANGSTROM_TO_BOHR;

/// `[cell]` — a 3-D periodic system. The `[molecule]` XYZ supplies the atoms
/// of the reference cell (Å, as every XYZ); this section supplies the lattice
/// and the periodic knobs. Every knob mirrors a keyword of the Python
/// periodic bindings (`run_rhf_gamma`, `run_uhf_gamma`, ..., `run_drpa_kpts`)
/// and is STRICT: an unknown value, or a knob the selected route would
/// ignore, is an error (see [`periodic_plan`]).
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct CellCfg {
    /// Lattice vectors as ROWS, `[[ax,ay,az],[bx,by,bz],[cx,cy,cz]]`, in `unit`.
    pub lattice: [[f64; 3]; 3],
    /// Unit of `lattice`, `omega` (its inverse), `neighbour_cutoff` and `neighbour_switch`:
    /// `"angstrom"` (default) or `"bohr"`.
    pub unit: Option<String>,
    /// k-point mesh `[n1, n2, n3]`. Absent = the Gamma point only (the Gamma
    /// drivers). Present (even `[1, 1, 1]`) = the k-point drivers, which
    /// exist for `rhf`, `uhf`, `rimp2` and `pdep-rpa` only.
    pub kmesh: Option<[usize; 3]>,
    /// Mesh centring (`kmesh` only): `"gamma"` (default) or `"mp"`.
    pub centring: Option<String>,
    /// Exchange G = 0 treatment: `"ewald"` (default) or `"none"`.
    pub exxdiv: Option<String>,
    /// J/K builder: `"dense"` (default; toy-scale dense AFT oracle) or
    /// `"rsgdf"` (range-separated GDF; requires `auxbasis`).
    pub jk: Option<String>,
    /// RS-GDF auxiliary basis (bundled name); `jk = "rsgdf"` only.
    pub auxbasis: Option<String>,
    /// Opt-in RS-GDF range split (`ferric_pbc::rsgdf::RangeSplit`): `false`
    /// (default, off), `true` (λ = `DEFAULT_RANGE_SPLIT_LAMBDA`) or a
    /// positive number (λ). `jk = "rsgdf"` with `task = "energy"` only
    /// (Gamma point or `kmesh`).
    pub range_split: Option<RangeSplitKey>,
    /// Nuclear-attraction Ewald split, in `unit`⁻¹ (> 0). Absent =
    /// `ferric_pbc::hcore::default_hcore_omega`:
    /// `min(2.5 sqrt(pi) / volume^(1/3), 0.9636 Bohr⁻¹)` (the cap puts the
    /// hcore G sphere on the RS-GDF one, so with `gdf_omega` set it is
    /// `0.9636 · gdf_omega`). A given value is used as is.
    pub omega: Option<f64>,
    /// RS-GDF Ewald split ω_gdf, in `unit`⁻¹ like `omega` (finite, > 0);
    /// `jk = "rsgdf"` only. Absent = `ferric_pbc::rsgdf::DEFAULT_RSGDF_OMEGA`
    /// (1 Bohr⁻¹), today's build bit for bit. Any value gives the same
    /// energy up to the fit's truncation; it moves work between the SR
    /// lattice sums (radii ∝ 1/ω) and the LR G sphere (|G| ≤ 2ω√ln(1/p)).
    /// With `omega` absent, the default hcore split's cap follows it
    /// (`ferric_pbc::hcore::default_hcore_omega_for_gdf`). The string
    /// `"auto"` (opt-in; the default stays 1 Bohr⁻¹) lets ferric pick ω from
    /// a cost model of this cell (`ferric_pbc::rsgdf::auto_omega`): Gamma
    /// point, task = "energy" only, refused elsewhere by name.
    pub gdf_omega: Option<GdfOmegaKey>,
    /// Column rotation of generally contracted shells in the short-range
    /// walks (`ferric_pbc::SrColumnRotation` on both the RS-GDF SR 3-centre
    /// sum and the hcore SR attraction). Absent (default): on for a
    /// `jk = "rsgdf"` run (Gamma or `kmesh` energy, and the Gamma
    /// `task = "optimize"`: the forces differentiate the same rotated walks),
    /// off with `jk = "dense"`. `false`:
    /// off (the unrotated build bit for bit). `true`: on, refused by name
    /// where it cannot be honoured (see `resolve_sr_column_rotation`). Same
    /// energy to the screening precision, fewer SR integral calls on
    /// cc-pVXZ-style bases.
    pub sr_column_rotation: Option<bool>,
    /// Cap on the dense AFT ERI tensor, GiB (> 0; default 0.5); `jk =
    /// "dense"` only.
    pub max_eri_gb: Option<f64>,
    /// Open-shell SCF with `exxdiv = "ewald"` only: `"staged"` (default) or
    /// `"direct"`.
    pub ewald_start: Option<String>,
    /// `rimp2` / `pdep-rpa` only, REQUIRED there: `"shifted"` or `"unshifted"`.
    pub denominators: Option<String>,
    /// Frozen core orbitals (`rimp2` / `pdep-rpa` only; default 0).
    pub frozen_core: Option<usize>,
    /// dRPA frequency points (`pdep-rpa` only; Gamma needs `jk = "rsgdf"`,
    /// k-point needs `drpa_energy = "quadrature"`). Default 40.
    pub quad_points: Option<usize>,
    /// k-point dRPA energy construction: `"quadrature"` (default),
    /// `"plasmon"` or `"second-order"`. `pdep-rpa` with `kmesh` only.
    pub drpa_energy: Option<String>,
    /// k-point SCF orbital-gradient threshold (`kmesh` only; default 1e-9).
    pub grad_conv: Option<f64>,
    /// Print the analytic 3x3 stress tensor of the converged SCF
    /// (Hartree/Bohr^3 and GPa) and write it to the run log's `run_end`
    /// record. `task = "energy"` on rhf / uhf / rohf / ksdft, at the Gamma
    /// point or with `kmesh`; the same functional and J/K allowlists as the
    /// Python bindings' `with_stress`. Default false.
    pub stress: Option<bool>,
    /// Periodic XC grid radial points (Kohn-Sham routes only; default 75).
    pub n_radial: Option<usize>,
    /// Periodic XC grid Lebedev points (Kohn-Sham routes only; default 302).
    pub n_angular: Option<usize>,
    /// Periodic XC grid image cutoff in `unit` (Kohn-Sham routes only; absent
    /// = no cutoff, the exact partition weights; with `neighbour_switch` W,
    /// max(10 Bohr, covering-radius bound) + W).
    pub neighbour_cutoff: Option<f64>,
    /// Width (in `unit`) of the smooth taper on the XC grid's neighbour mask
    /// (Kohn-Sham routes only; absent or 0 = no taper).
    pub neighbour_switch: Option<f64>,
}

/// The raw `[cell] gdf_omega` value: a positive number (in `unit`⁻¹) or the
/// string `"auto"`. Any other string is a parse error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GdfOmegaKey {
    Value(f64),
    Auto,
}

impl GdfOmegaKey {
    /// The explicit value; `None` for `"auto"`.
    fn value(self) -> Option<f64> {
        match self {
            GdfOmegaKey::Value(w) => Some(w),
            GdfOmegaKey::Auto => None,
        }
    }
}

impl<'de> Deserialize<'de> for GdfOmegaKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = GdfOmegaKey;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a positive number (the RS-GDF omega) or the string \"auto\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<GdfOmegaKey, E> {
                Ok(GdfOmegaKey::Value(v))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<GdfOmegaKey, E> {
                Ok(GdfOmegaKey::Value(v as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<GdfOmegaKey, E> {
                Ok(GdfOmegaKey::Value(v as f64))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<GdfOmegaKey, E> {
                if v == "auto" {
                    Ok(GdfOmegaKey::Auto)
                } else {
                    Err(E::custom(format!(
                        "gdf_omega = {v:?}: the only accepted string is \"auto\" (or give a \
                         positive number)"
                    )))
                }
            }
        }
        d.deserialize_any(V)
    }
}

/// The raw `[cell] range_split` value: a flag or an explicit λ. Resolved
/// (and refused where the route cannot honour it) by [`periodic_plan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RangeSplitKey {
    Flag(bool),
    Lambda(f64),
}

impl<'de> Deserialize<'de> for RangeSplitKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = RangeSplitKey;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("false, true, or a positive number (the range-split lambda)")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<RangeSplitKey, E> {
                Ok(RangeSplitKey::Flag(v))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<RangeSplitKey, E> {
                Ok(RangeSplitKey::Lambda(v))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<RangeSplitKey, E> {
                Ok(RangeSplitKey::Lambda(v as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<RangeSplitKey, E> {
                Ok(RangeSplitKey::Lambda(v as f64))
            }
        }
        d.deserialize_any(V)
    }
}

/// Which `ferric-pbc` driver a periodic run dispatches to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeriodicRoute {
    Rhf,
    Rks,
    Uhf,
    Uks,
    Rohf,
    Roks,
    Mp2,
    Drpa,
}

impl PeriodicRoute {
    /// Printed label (`RHF`, `UKS`, `MP2`, ...).
    pub fn label(self) -> &'static str {
        match self {
            PeriodicRoute::Rhf => "RHF",
            PeriodicRoute::Rks => "RKS",
            PeriodicRoute::Uhf => "UHF",
            PeriodicRoute::Uks => "UKS",
            PeriodicRoute::Rohf => "ROHF",
            PeriodicRoute::Roks => "ROKS",
            PeriodicRoute::Mp2 => "MP2",
            PeriodicRoute::Drpa => "dRPA",
        }
    }
    /// A multiplicity-1, even-electron route (RHF/RKS and the correlation
    /// methods on top of RHF).
    pub fn closed_shell(self) -> bool {
        matches!(
            self,
            PeriodicRoute::Rhf | PeriodicRoute::Rks | PeriodicRoute::Mp2 | PeriodicRoute::Drpa
        )
    }
    pub fn open_shell(self) -> bool {
        !self.closed_shell()
    }
    pub fn kohn_sham(self) -> bool {
        matches!(
            self,
            PeriodicRoute::Rks | PeriodicRoute::Uks | PeriodicRoute::Roks
        )
    }
    pub fn correlated(self) -> bool {
        matches!(self, PeriodicRoute::Mp2 | PeriodicRoute::Drpa)
    }
    /// Single k-point capability check: `Ok(())` when a `[cell] kmesh` run
    /// of this route (with `functional` on a Kohn-Sham route) has a driver,
    /// else a typed refusal naming what is not yet supported. This is the
    /// one place to widen when a k-point driver lands (open-shell hybrid
    /// meta-GGA derivatives, range-separated meta-GGA derivatives, ...); the dispatcher in
    /// `periodic.rs` must gain the matching arm.
    ///
    /// Energy gate: LDA, GGA, global hybrids and the range-separated hybrids
    /// (HSE06, CAM-B3LYP, wB97X) on every Kohn-Sham route; the pure
    /// meta-GGAs SCAN / r2SCAN / TPSS on the RKS, UKS and ROKS routes (UKS /
    /// ROKS through the library `resolve_kuks_functional` /
    /// `resolve_kroks_functional`, either J/K); the SCAN0 / TPSSh hybrid
    /// meta-GGAs and the range-separated LC-TMLYP on RKS, UKS and ROKS (the
    /// open-shell ones with force and stress since #731) and, closed shell, the
    /// M06-2X / r2SCAN0 energies (#731). The
    /// force, optimize and stress gates are the separate library allowlist
    /// `ferric_pbc::kxcgrad::check_deriv_functional`.
    pub fn check_kpoint_support(self, functional: Option<&str>) -> Result<(), String> {
        match self {
            PeriodicRoute::Rhf
            | PeriodicRoute::Uhf
            | PeriodicRoute::Rohf
            | PeriodicRoute::Mp2
            | PeriodicRoute::Drpa => Ok(()),
            PeriodicRoute::Rks | PeriodicRoute::Uks | PeriodicRoute::Roks => {
                let f = functional.unwrap_or_default();
                let energy = match self {
                    PeriodicRoute::Rks if ferric_pbc::rsh::is_range_separated(f) => Ok(()),
                    PeriodicRoute::Rks => ferric_pbc::dft::resolve_periodic_functional_mgga(
                        f,
                        ferric_pbc::kxcgrad::is_validated_mgga_energy(f),
                    )
                    .map(|_| ()),
                    PeriodicRoute::Uks => ferric_pbc::kuks::resolve_kuks_functional(f),
                    _ => ferric_pbc::kroks::resolve_kroks_functional(f),
                };
                energy.map_err(|e| {
                    format!(
                        "[cell] kmesh with functional {f:?}: {e}. k-point {} supports {}",
                        self.label(),
                        if self == PeriodicRoute::Rks {
                            "LDA, GGA and global-hybrid functionals, the SCAN / r2SCAN / \
                             TPSS meta-GGAs, the SCAN0 / TPSSh / M06-2X / r2SCAN0 hybrid \
                             meta-GGAs, the LC-TMLYP range-separated meta-GGA and \
                             range-separated hybrids"
                        } else {
                            "LDA, GGA and global-hybrid functionals, the SCAN / r2SCAN / \
                             TPSS meta-GGAs, the SCAN0 / TPSSh hybrid meta-GGAs and the \
                             LC-TMLYP range-separated meta-GGA (energy) and \
                             range-separated hybrids"
                        }
                    )
                })
            }
        }
    }
}

/// The J/K builder of a periodic run.
#[derive(Debug, Clone)]
pub enum PeriodicJk {
    /// Dense pure-AFT ERI, hard-capped at `max_eri_bytes`.
    Dense { max_eri_bytes: usize },
    /// RS-GDF with a bundled aux basis and an optional explicit budget
    /// (`None` = ferric's unified budget chain). `range_split`: the opt-in
    /// split's λ (`None` = off, today's construction bit for bit); only ever
    /// `Some` on an energy run. `gdf_omega_bohr`: the RS-GDF Ewald split
    /// (Bohr⁻¹; `None` = `DEFAULT_RSGDF_OMEGA`, bit for bit).
    /// `gdf_omega_auto`: `[cell] gdf_omega = "auto"` (then `gdf_omega_bohr`
    /// is `None` until `crate::periodic` resolves it from the cell; only
    /// ever `true` on a Gamma-point energy run).
    RsGdf {
        auxbasis: String,
        budget_bytes: Option<usize>,
        range_split: Option<f64>,
        gdf_omega_bohr: Option<f64>,
        gdf_omega_auto: bool,
    },
}

/// Default `[optimize] stress_thresh` (GPa). Read against the force thresholds
/// it accompanies (`g_max` 4.5e-4 Hartree/Bohr is 0.023 eV/Angstrom): 0.1 GPa
/// is CASTEP's default stress tolerance and the same order as Quantum ESPRESSO's
/// `press_conv_thr` (0.05 GPa); it is 100x the ferric stress's agreement with
/// finite differences of its own energy (1e-7 Hartree/Bohr^3 = 0.003 GPa, the
/// anchors of `tests/pbc_stress.rs`), so the test is not decided by noise.
pub const DEFAULT_STRESS_THRESH_GPA: f64 = 0.1;

/// The resolved `[optimize] cell` of a periodic optimization (`cell` is not
/// `"fixed"`).
#[derive(Debug, Clone)]
pub struct CellRelaxPlan {
    pub mode: ferric_pbc::cellopt::CellMode,
    /// External pressure, GPa.
    pub pressure_gpa: f64,
    /// `max |sigma + P I|` below which the stress counts as converged, GPa.
    pub stress_thresh_gpa: f64,
}

/// A fully validated periodic run: what `crate::periodic` executes. Every
/// field is resolved (units converted to Bohr, strings parsed, the Python
/// bindings' defaults filled in where a key was not written).
#[derive(Debug, Clone)]
pub struct PeriodicPlan {
    pub route: PeriodicRoute,
    /// XC functional (Kohn-Sham routes only).
    pub functional: Option<String>,
    pub lattice_bohr: [[f64; 3]; 3],
    /// `true` when `[cell] unit = "bohr"` (for the printout only).
    pub unit_bohr: bool,
    pub omega_bohr: Option<f64>,
    pub exxdiv: ferric_pbc::ExxDiv,
    pub jk: PeriodicJk,
    /// `Some` = k-point drivers.
    pub kmesh: Option<([usize; 3], ferric_pbc::MeshCentring)>,
    /// Open-shell routes: how an `exxdiv = "ewald"` SCF starts.
    pub ewald_start: ferric_pbc::EwaldStart,
    pub denominators: Option<ferric_pbc::Mp2Denominators>,
    pub frozen_core: usize,
    pub quad_points: Option<usize>,
    pub drpa_energy: ferric_pbc::KDrpaEnergy,
    pub max_iter: usize,
    /// `[scf] max_iter` was written. When it was not, the ROKS route keeps
    /// `GammaRoksConfig::new`'s own cap (600 for a hybrid, with its level
    /// shift) instead of `max_iter` (200).
    pub max_iter_explicit: bool,
    /// Gamma SCF density threshold.
    pub density_conv: f64,
    /// k-point SCF energy threshold (per cell).
    pub energy_conv: f64,
    /// k-point SCF orbital-gradient threshold.
    pub grad_conv: f64,
    /// k-point ROHF / ROKS `[scf] level_shift` (Hartree) where WRITTEN;
    /// `None` = the solver's automatic shift (0.05, ramped out, for a hybrid
    /// ROKS; 0 for LDA/GGA and ROHF; `ferric_pbc::kroks::KRohfConfig`).
    pub level_shift: Option<f64>,
    pub n_radial: usize,
    pub n_angular: usize,
    pub neighbour_cutoff_bohr: Option<f64>,
    /// `[cell] neighbour_switch` in Bohr (0 = no taper).
    pub neighbour_switch_bohr: f64,
    /// The resolved `[cell] sr_column_rotation`: the hcore and RS-GDF builds
    /// run their SR walks column-rotated. Only ever `true` with `jk =
    /// "rsgdf"` (the default there).
    pub sr_column_rotation: bool,
    /// Why `sr_column_rotation` resolved as it did (header and run log),
    /// e.g. `"on (default)"` or `"off (default: kmesh ...)"`.
    pub sr_column_rotation_note: &'static str,
    /// `method.task = "optimize"`: Gamma-point SCF routes (RHF/UHF/ROHF/RKS/
    /// UKS/ROKS) and k-point RHF/UHF, either J/K; atoms at a fixed lattice unless
    /// `cell_relax` (`[optimize] cell`) relaxes the lattice with them.
    pub optimize: bool,
    /// `[optimize] cell = "full" | "isotropic"`: the lattice relaxes with the
    /// atoms (`None` = fixed lattice, today's optimize bit for bit).
    pub cell_relax: Option<CellRelaxPlan>,
    /// `[cell] stress = true`: a `task = "energy"` run (Gamma point or k-point
    /// mesh) also computes and prints the analytic stress tensor (the gates of
    /// the Python `with_stress` path: `ferric_pbc::kxcgrad::
    /// check_kpoint_deriv_*` at a mesh, `ferric_pbc::dft::check_gamma_*_request`
    /// at the Gamma point).
    pub stress: bool,
}

/// The error of a kind that is a density functional and got none.
fn require_functional(kind: &str, functional: Option<&str>) -> Result<(), String> {
    match (methods::entry(kind).functional, functional) {
        (Functional::Dft { required: true }, None) => Err(format!(
            "method.kind = \"{kind}\" needs a functional: set [dft] functional, for example \
             \"PBE\", \"PBE0\" or \"wB97X-V\" (\"LDA\" was the default before)"
        )),
        _ => Ok(()),
    }
}

/// `method.kind` (+ `[dft] functional`, multiplicity) -> periodic route,
/// mirroring the molecular `Config::dispatch_kind`: `rhf`/`uhf`/`rohf` with a
/// functional are RKS/UKS/ROKS, `ksdft` is RKS (UKS for an open shell),
/// with the functional required.
fn periodic_route(
    kind: &str,
    functional: Option<&str>,
    multiplicity: usize,
) -> Result<(PeriodicRoute, Option<String>), String> {
    let m = methods::entry(kind);
    let Some(routes) = m.periodic else {
        return Err(format!(
            "method.kind = \"{kind}\" is not implemented for periodic systems ([cell] is \
             present). Periodic kinds: {}",
            methods::quoted(|m| m.periodic.is_some())
        ));
    };
    require_functional(kind, functional)?;
    let picks_its_shell = matches!(m.functional, Functional::Dft { required: true });
    let functional = functional.map(str::to_string);
    let route = match (&functional, routes.ks) {
        (None, _) => routes.hf,
        (Some(_), None) => {
            return Err(format!(
                "[dft] functional is not read by periodic method.kind = \"{kind}\" (its \
                 reference is periodic RHF); remove it"
            ))
        }
        // `ksdft` picks its shell from the multiplicity.
        (Some(_), Some(_)) if picks_its_shell && multiplicity > 1 => PeriodicRoute::Uks,
        (Some(_), Some(ks)) => ks,
    };
    Ok((route, functional))
}

/// The keys written in the raw TOML table `section` (empty if absent).
fn raw_keys<'a>(raw: &'a toml::Value, section: &str) -> Vec<&'a str> {
    raw.get(section)
        .and_then(|v| v.as_table())
        .map(|t| t.keys().map(String::as_str).collect())
        .unwrap_or_default()
}

/// A finite, strictly positive float knob.
fn cell_positive(name: &str, v: f64) -> Result<f64, String> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(format!("[cell] {name} must be finite and > 0, got {v}"))
    }
}

/// Resolve `[cell] gdf_omega` (in `unit`⁻¹) to Bohr⁻¹. RS-GDF only: the
/// dense J/K has no RS-GDF split, so a value there is refused by name
/// (checked before the value, which that path never reads). `"auto"` is
/// `Ok(None)` here (no explicit value; `ferric_pbc::rsgdf::auto_omega`
/// chooses it from the cell at run time, see [`resolve_gdf_omega_auto`]).
fn resolve_gdf_omega(
    key: Option<GdfOmegaKey>,
    rsgdf: bool,
    to_bohr: f64,
) -> Result<Option<f64>, String> {
    let Some(key) = key else {
        return Ok(None);
    };
    if !rsgdf {
        return Err(gdf_omega_dense_message(key));
    }
    key.value()
        .map(|w| cell_positive("gdf_omega", w).map(|v| v / to_bohr))
        .transpose()
}

/// The refusal of any `gdf_omega` value with `jk = "dense"`.
fn gdf_omega_dense_message(key: GdfOmegaKey) -> String {
    let shown = match key {
        GdfOmegaKey::Value(w) => w.to_string(),
        GdfOmegaKey::Auto => "\"auto\"".into(),
    };
    format!(
        "[cell] gdf_omega = {shown} is the RS-GDF Ewald split and is ignored by jk = \
         \"dense\"; set jk = \"rsgdf\" (with an auxbasis) or drop gdf_omega. The \
         nuclear-attraction split is [cell] omega"
    )
}

/// `gdf_omega = "auto"` is calibrated for the Gamma-point energy build only:
/// the k-point builds (full G sphere, different walk) and the optimizer's
/// derivative builds (no range split) were not measured, so
/// it is refused there by name rather than half-applied.
fn resolve_gdf_omega_auto(
    key: Option<GdfOmegaKey>,
    kpoints: bool,
    optimize: bool,
) -> Result<bool, String> {
    if key != Some(GdfOmegaKey::Auto) {
        return Ok(false);
    }
    if kpoints {
        return Err(
            "[cell] gdf_omega = \"auto\" is calibrated for the Gamma-point build; \
                    with kmesh set a number (or drop gdf_omega for the default 1 Bohr^-1)"
                .into(),
        );
    }
    if optimize {
        return Err(
            "[cell] gdf_omega = \"auto\" is calibrated for energy runs; with task = \
                    \"optimize\" set a number (or drop gdf_omega for the default 1 Bohr^-1)"
                .into(),
        );
    }
    Ok(true)
}

/// Resolve the opt-in `[cell] range_split` key. Energy runs (Gamma or
/// kmesh) on jk = "rsgdf" only. `false` is today's construction, which every
/// route runs, so it is accepted anywhere. An explicit λ must be finite and
/// > 0. Whether a force or stress may be asked of the split is the library
/// gate's ([`check_split_deriv_request`]).
fn resolve_range_split(key: Option<RangeSplitKey>, rsgdf: bool) -> Result<Option<f64>, String> {
    let lambda = match key {
        None | Some(RangeSplitKey::Flag(false)) => return Ok(None),
        Some(RangeSplitKey::Lambda(l)) => cell_positive("range_split", l)?,
        Some(RangeSplitKey::Flag(true)) => ferric_pbc::rsgdf::DEFAULT_RANGE_SPLIT_LAMBDA,
    };
    if !rsgdf {
        return Err(
            "[cell] range_split partitions the RS-GDF short-range sums and requires \
             jk = \"rsgdf\"; jk = \"dense\" would ignore it"
                .into(),
        );
    }
    Ok(Some(lambda))
}

/// The library's range-split derivative gate
/// (`ferric_pbc::rsgdf::split_gate::check_range_split_deriv`, the one the
/// Python `with_gradient` / `with_stress` run, so the two cannot diverge) for
/// a plan whose `jk` carries a split; `what` names the request in this CLI's
/// vocabulary. No split passes.
fn check_split_deriv_request(
    route: PeriodicRoute,
    functional: Option<&str>,
    jk: &PeriodicJk,
    kpoints: bool,
    deriv: ferric_pbc::kxcgrad::Deriv,
    what: &str,
) -> Result<(), String> {
    use ferric_pbc::rsgdf::split_gate::{
        check_range_split_deriv, SplitDerivRequest, SplitDerivRoute,
    };
    let PeriodicJk::RsGdf {
        range_split: Some(lambda),
        ..
    } = jk
    else {
        return Ok(());
    };
    let route = match route {
        PeriodicRoute::Rhf => SplitDerivRoute::Rhf,
        PeriodicRoute::Uhf => SplitDerivRoute::Uhf,
        PeriodicRoute::Rohf => SplitDerivRoute::Rohf,
        PeriodicRoute::Rks => SplitDerivRoute::Rks,
        PeriodicRoute::Uks => SplitDerivRoute::Uks,
        PeriodicRoute::Roks => SplitDerivRoute::Roks,
        // Correlated routes are refused before any derivative gate.
        PeriodicRoute::Mp2 | PeriodicRoute::Drpa => return Ok(()),
    };
    let req = SplitDerivRequest {
        route,
        functional,
        lambda: *lambda,
        gamma_point: !kpoints,
    };
    check_range_split_deriv(&req, &[deriv]).map_err(|e| format!("{what}: {e}"))
}

/// Resolve the `[cell] sr_column_rotation` key to `(on, note)`. `false` is
/// the unrotated build, which every route runs, so it is accepted anywhere.
/// Absent (the default) is ON exactly where `true` is accepted and silently
/// OFF elsewhere (the note says why). `true` is refused by name wherever it
/// cannot be honoured:
///
/// * `jk = "dense"`: the rotation is a cost knob of the RS-GDF SR 3-centre
///   walk; the dense AFT oracle has no such walk, and rotating only the
///   hcore SR attraction there would buy nothing measurable, so the key is
///   refused rather than half-applied (and the default keeps the dense
///   oracle unrotated).
///
/// `kmesh` accepts it: the k-point hcore and RS-GDF energy builders run the
/// same rotated walks, back-transformed before the phase contraction.
/// `task = "optimize"` accepts it (Gamma point and k-point RHF/UHF): the force
/// builders differentiate the same rotated walks the energy runs.
fn resolve_sr_column_rotation(
    key: Option<bool>,
    rsgdf: bool,
) -> Result<(bool, &'static str), String> {
    match key {
        Some(false) => Ok((false, "off (sr_column_rotation = false)")),
        None if !rsgdf => Ok((false, "off (default: not applied with jk = \"dense\")")),
        None => Ok((true, "on (default)")),
        Some(true) if !rsgdf => Err(
            "[cell] sr_column_rotation rotates the RS-GDF short-range walks and requires \
             jk = \"rsgdf\" (with an auxbasis); jk = \"dense\" would ignore it"
                .into(),
        ),
        Some(true) => Ok((true, "on (sr_column_rotation = true)")),
    }
}

/// Resolve the short-range knobs of `[cell]` once the J/K, the mesh and the
/// task are known: the range split (installed into an RS-GDF `jk`) and the
/// SR column rotation (`(on, note)`).
fn resolve_sr_knobs(
    c: &CellCfg,
    jk: PeriodicJk,
    rsgdf: bool,
    kpoints: bool,
    optimize: bool,
) -> Result<(PeriodicJk, (bool, &'static str)), String> {
    let range_split = resolve_range_split(c.range_split, rsgdf)?;
    let rotation = resolve_sr_column_rotation(c.sr_column_rotation, rsgdf)?;
    let auto = resolve_gdf_omega_auto(c.gdf_omega, kpoints, optimize)?;
    Ok((jk_with_sr_knobs(jk, range_split, auto), rotation))
}

/// Install the resolved range split and the `gdf_omega = "auto"` flag into an
/// RS-GDF J/K choice; the dense builder has neither and passes through
/// unchanged.
fn jk_with_sr_knobs(jk: PeriodicJk, range_split: Option<f64>, auto: bool) -> PeriodicJk {
    match jk {
        PeriodicJk::RsGdf {
            auxbasis,
            budget_bytes,
            gdf_omega_bohr,
            ..
        } => PeriodicJk::RsGdf {
            auxbasis,
            budget_bytes,
            range_split,
            gdf_omega_bohr,
            gdf_omega_auto: auto,
        },
        dense => dense,
    }
}

/// The binding derivative family of a Kohn-Sham route.
fn deriv_spin(route: PeriodicRoute) -> ferric_pbc::kxcgrad::DerivSpin {
    use ferric_pbc::kxcgrad::DerivSpin;
    match route {
        PeriodicRoute::Rks => DerivSpin::Restricted,
        PeriodicRoute::Uks => DerivSpin::Unrestricted,
        _ => DerivSpin::RestrictedOpen,
    }
}

/// The `task = "optimize"` gates beyond the energy gate
/// (`check_kpoint_support`; correlated routes are refused earlier). The force
/// has its own functional allowlist, independent of the energy gate, so
/// widening the energy path cannot silently enable an optimize: at a k-point
/// mesh the library `ferric_pbc::kxcgrad::check_deriv_functional` (per route
/// and J/K, `rsgdf`); at the Gamma point the library request gates
/// (`check_gamma_rks_request`: the SCAN / r2SCAN / TPSS and SCAN0 / TPSSh force
/// through the 1x1x1 route on either J/K, closed shell, and the closed-shell
/// LC-TMLYP force on either J/K; `check_gamma_uks_request` /
/// `check_gamma_roks_request`: the open-shell SCAN / r2SCAN / TPSS and SCAN0 /
/// TPSSh force on either J/K, the LC-TMLYP force on the dense-AFT J/K, and the
/// validated range-separated hybrid force on either J/K).
/// Whether the periodic optimizer warm-starts this route's SCF from the
/// previous step's density: the k-point RHF and RKS derivative routes do
/// (`periodic.rs` `KWarmStart`, read by `k_derivs_rhf` / `k_derivs_rks`);
/// the Gamma-point routes and the k-point open-shell ones solve each step
/// from their own guess. `[optimize] scf_warm_start = true` is admitted
/// exactly where this is true.
pub(crate) fn periodic_warm_start(route: PeriodicRoute, kpoints: bool) -> bool {
    kpoints && matches!(route, PeriodicRoute::Rhf | PeriodicRoute::Rks)
}

fn check_optimize_gate(
    route: PeriodicRoute,
    functional: Option<&str>,
    kpoints: bool,
    rsgdf: bool,
) -> Result<(), String> {
    if !route.kohn_sham() {
        return Ok(());
    }
    use ferric_pbc::kxcgrad::Deriv::Force;
    let f = functional.unwrap_or_default();
    if !kpoints {
        let gate = match route {
            PeriodicRoute::Rks => ferric_pbc::dft::check_gamma_rks_request(f, &[Force], rsgdf),
            PeriodicRoute::Uks => ferric_pbc::dft::check_gamma_uks_request(f, &[Force]),
            _ => ferric_pbc::dft::check_gamma_roks_request(f, &[Force]),
        };
        return gate.map_err(|e| format!("method.task = \"optimize\" with [cell]: {e}"));
    }
    ferric_pbc::kxcgrad::check_deriv_functional(deriv_spin(route), rsgdf, f)
        .map_err(|e| format!("method.task = \"optimize\" with [cell] kmesh: {e}"))
}

/// The Gamma-point stress gates, the library's own (the ones the Python
/// `run_*_gamma(with_stress=True)` runs, so the two cannot diverge): the
/// closed-shell request gate (`check_gamma_rks_request`: validated
/// range-separated hybrids (LC-TMLYP included) on either J/K, SCAN / r2SCAN /
/// TPSS and SCAN0 / TPSSh on either J), the
/// open-shell ones (`check_gamma_uks_request`, `check_gamma_roks_request`:
/// SCAN / r2SCAN / TPSS and SCAN0 / TPSSh on either J, LC-TMLYP on the
/// dense-AFT J and the validated range-separated hybrids; no other open-shell
/// meta-GGA). The ROHF / ROKS stress on RS-GDF
/// J/K has no native entry: it is the 1x1x1 k-point stress on the SCF's own fit
/// (`ferric_pbc::gamma_mgga::gamma_{rohf,roks}_stress_jk`, the range-separated
/// and meta-GGA ROKS twins likewise), so no route is refused for the J/K kind.
/// Every refusal names the key.
fn check_gamma_stress_request(
    route: PeriodicRoute,
    functional: Option<&str>,
    rsgdf: bool,
    what: &str,
) -> Result<(), String> {
    use ferric_pbc::kxcgrad::Deriv::Stress;
    let f = functional.unwrap_or_default();
    let gate = match route {
        PeriodicRoute::Rks => ferric_pbc::dft::check_gamma_rks_request(f, &[Stress], rsgdf),
        PeriodicRoute::Uks => ferric_pbc::dft::check_gamma_uks_request(f, &[Stress]),
        PeriodicRoute::Roks => ferric_pbc::dft::check_gamma_roks_request(f, &[Stress]),
        _ => Ok(()),
    };
    gate.map_err(|e| format!("{what}: {e}"))
}

/// `[cell] stress`: the analytic stress of a `task = "energy"` run, at the
/// Gamma point or a k-point mesh. Every refusal names the key. The functional
/// and meta-GGA/J-K gates are the ones the Python `with_stress` path runs
/// (`ferric_pbc::kxcgrad::check_kpoint_deriv_functional` / `_cell` at a mesh,
/// [`check_gamma_stress_request`] at the Gamma point), so the two cannot
/// diverge.
fn resolve_stress(
    key: Option<bool>,
    route: PeriodicRoute,
    functional: Option<&str>,
    kpoints: bool,
    optimize: bool,
    cell_relax: bool,
    jk: &PeriodicJk,
) -> Result<bool, String> {
    if key != Some(true) {
        return Ok(false);
    }
    let what = "[cell] stress = true";
    if route.correlated() {
        return Err(format!(
            "{what}: periodic {} has no analytic stress (rhf, uhf, rohf and ksdft only, at \
             the Gamma point or a k-point mesh)",
            route.label()
        ));
    }
    if optimize {
        // The stress of an optimization is computed (and printed) only to
        // relax the lattice, `[optimize] cell`; at a fixed lattice it would be
        // reported by nothing.
        if !cell_relax {
            return Err(format!(
                "{what} is not available with method.task = \"optimize\" at a fixed lattice \
                 (the stress would not be used); set [optimize] cell = \"full\" or \
                 \"isotropic\" to relax the lattice with it (the final stress is printed), or \
                 use task = \"energy\""
            ));
        }
    }
    check_stress_gates(route, functional, kpoints, jk, what)?;
    Ok(true)
}

/// The analytic-STRESS gates of a periodic route: the range-split request,
/// then the Gamma request gate or the k-point functional gate (the library's
/// own, the ones the Python `with_stress` path runs). Shared by `[cell] stress`
/// and the variable-cell optimization, which needs the force AND the stress.
fn check_stress_gates(
    route: PeriodicRoute,
    functional: Option<&str>,
    kpoints: bool,
    jk: &PeriodicJk,
    what: &str,
) -> Result<(), String> {
    check_split_deriv_request(
        route,
        functional,
        jk,
        kpoints,
        ferric_pbc::kxcgrad::Deriv::Stress,
        what,
    )?;
    let rsgdf = matches!(jk, PeriodicJk::RsGdf { .. });
    if !kpoints {
        return check_gamma_stress_request(route, functional, rsgdf, what);
    }
    if route.kohn_sham() {
        let f = functional.unwrap_or_default();
        ferric_pbc::kxcgrad::check_kpoint_deriv_functional(deriv_spin(route), rsgdf, f, what)?;
    }
    Ok(())
}

/// `[optimize] cell` / `pressure` / `stress_thresh` of a periodic optimization.
/// `None` = a fixed lattice (the default, or `cell = "fixed"`). A variable cell
/// needs BOTH the analytic force and the analytic stress of its route: the
/// force gates already ran (`check_optimize_gate`,
/// `check_split_deriv_request(Force)`); the stress gates run here, and a route
/// with a force but no stress is refused by name with the library's message.
fn resolve_cell_relax(
    cfg: &Config,
    route: PeriodicRoute,
    functional: Option<&str>,
    kpoints: bool,
    jk: &PeriodicJk,
) -> Result<Option<CellRelaxPlan>, String> {
    use ferric_pbc::cellopt::CellMode;
    let o = &cfg.optimize;
    let mode = match o.cell.as_deref().map(str::to_ascii_lowercase).as_deref() {
        None | Some("fixed") => None,
        Some("full") => Some(CellMode::Full),
        Some("isotropic") => Some(CellMode::Isotropic),
        Some(other) => {
            return Err(format!(
                "[optimize] cell must be \"fixed\", \"full\" or \"isotropic\", got {other:?}"
            ))
        }
    };
    let Some(mode) = mode else {
        for (key, set) in [
            ("pressure", o.pressure.is_some()),
            ("stress_thresh", o.stress_thresh.is_some()),
        ] {
            if set {
                return Err(format!(
                    "[optimize] {key} is read only by a variable-cell optimization; set \
                     [optimize] cell = \"full\" or \"isotropic\" (the default \"fixed\" moves \
                     the atoms at a fixed lattice and would ignore it)"
                ));
            }
        }
        return Ok(None);
    };
    let what = format!(
        "[optimize] cell = \"{}\" (the variable-cell optimization follows the analytic stress)",
        o.cell.as_deref().unwrap_or_default().to_ascii_lowercase()
    );
    check_stress_gates(route, functional, kpoints, jk, &what)?;
    let pressure_gpa = o.pressure.unwrap_or(0.0);
    if !pressure_gpa.is_finite() {
        return Err(format!(
            "[optimize] pressure must be finite, got {pressure_gpa}"
        ));
    }
    let stress_thresh_gpa = o.stress_thresh.unwrap_or(DEFAULT_STRESS_THRESH_GPA);
    if !(stress_thresh_gpa.is_finite() && stress_thresh_gpa > 0.0) {
        return Err(format!(
            "[optimize] stress_thresh must be finite and > 0 (GPa), got {stress_thresh_gpa}"
        ));
    }
    Ok(Some(CellRelaxPlan {
        mode,
        pressure_gpa,
        stress_thresh_gpa,
    }))
}

/// Refuse every section and key the periodic path would not read. The
/// periodic drivers take only the `[cell]` knobs, `[scf]` max_iter /
/// density_conv (Gamma) / energy_conv (k-point), `[dft] functional` (Kohn-Sham
/// routes), `[memory]` budget (RS-GDF) and `[optimize]` (task = "optimize");
/// anything else would be a silent no-op.
fn periodic_raw_key_check(
    raw: &toml::Value,
    route: PeriodicRoute,
    kpoints: bool,
    rsgdf: bool,
    optimize: bool,
) -> Result<(), String> {
    let Some(top) = raw.as_table() else {
        return Ok(());
    };
    for section in top.keys() {
        match section.as_str() {
            "molecule" | "basis" | "method" | "cell" | "output" => {}
            "optimize" if optimize => {}
            "scf" => {
                for key in raw_keys(raw, "scf") {
                    let ok = match key {
                        "max_iter" => true,
                        "density_conv" => !kpoints,
                        "energy_conv" => kpoints,
                        "level_shift" => {
                            kpoints && matches!(route, PeriodicRoute::Rohf | PeriodicRoute::Roks)
                        }
                        _ => false,
                    };
                    if !ok {
                        return Err(format!(
                            "[scf] {key} is not read by the periodic ([cell]) {} path. It \
                             reads [scf] max_iter, density_conv (Gamma point), energy_conv \
                             (k-point mesh) and level_shift (k-point ROHF / ROKS) only",
                            if kpoints { "k-point" } else { "Gamma-point" }
                        ));
                    }
                }
            }
            "dft" => {
                for key in raw_keys(raw, "dft") {
                    if key != "functional" || !route.kohn_sham() {
                        return Err(format!(
                            "[dft] {key} is not read by the periodic ([cell]) {} route; the \
                             periodic path reads only [dft] functional, on a Kohn-Sham route",
                            route.label()
                        ));
                    }
                }
            }
            "memory" => {
                if !rsgdf {
                    return Err(
                        "[memory] bounds RS-GDF and is ignored by the periodic [cell] jk = \
                         \"dense\" path; bound the dense tensor with [cell] max_eri_gb instead"
                            .into(),
                    );
                }
            }
            other => {
                return Err(format!(
                    "[{other}] is not read by the periodic ([cell]) path; remove it. \
                     Periodic correlation knobs (denominators, frozen_core, quad_points, \
                     drpa_energy) live in [cell]"
                ));
            }
        }
    }
    Ok(())
}

/// The `[scf]` knobs a periodic run reads: the user's value where WRITTEN,
/// else the periodic default (`periodic_raw_key_check` has already refused
/// every other key, and `level_shift` off the k-point ROHF / ROKS routes).
struct PeriodicScfKnobs {
    max_iter: usize,
    max_iter_explicit: bool,
    density_conv: f64,
    energy_conv: f64,
    level_shift: Option<f64>,
}

fn periodic_scf_knobs(cfg: &Config, raw: &toml::Value) -> Result<PeriodicScfKnobs, String> {
    let written = raw_keys(raw, "scf");
    let max_iter_explicit = written.contains(&"max_iter");
    let max_iter = if max_iter_explicit {
        cfg.scf.max_iter
    } else {
        ferric_pbc::DEFAULT_PERIODIC_SCF_MAX_ITER
    };
    let density_conv = if written.contains(&"density_conv") {
        cell_positive("density_conv ([scf])", cfg.scf.density_conv)?
    } else {
        ferric_pbc::DEFAULT_PERIODIC_SCF_DENSITY_CONV
    };
    let energy_conv = if written.contains(&"energy_conv") {
        cell_positive("energy_conv ([scf])", cfg.scf.energy_conv)?
    } else {
        ferric_pbc::KScfConfig::default().energy_conv
    };
    Ok(PeriodicScfKnobs {
        max_iter,
        max_iter_explicit,
        density_conv,
        energy_conv,
        level_shift: periodic_level_shift(cfg, &written)?,
    })
}

/// `[scf] level_shift` where written (admitted by `periodic_raw_key_check`
/// on the k-point ROHF / ROKS routes only): finite and >= 0, Hartree.
fn periodic_level_shift(cfg: &Config, written: &[&str]) -> Result<Option<f64>, String> {
    match cfg.scf.level_shift {
        Some(v) if written.contains(&"level_shift") => {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!(
                    "[scf] level_shift must be finite and >= 0 (Hartree), got {v}"
                ));
            }
            Ok(Some(v))
        }
        _ => Ok(None),
    }
}

/// `[cell] kmesh` / `centring` with the functional gates of the route: the
/// Gamma point (`None`) runs the Gamma gates, a mesh the k-point ones.
fn resolve_kmesh(
    c: &CellCfg,
    route: PeriodicRoute,
    functional: Option<&str>,
    jk: &PeriodicJk,
) -> Result<Option<([usize; 3], ferric_pbc::MeshCentring)>, String> {
    let Some(n) = c.kmesh else {
        if let Some(ce) = &c.centring {
            return Err(format!(
                "[cell] centring = {ce:?} only applies with kmesh; the Gamma-point run \
                 would ignore it"
            ));
        }
        check_gamma_meta_gga(route, functional, jk)?;
        return Ok(None);
    };
    if n.contains(&0) {
        return Err(format!("[cell] kmesh = {n:?}: every entry must be >= 1"));
    }
    route.check_kpoint_support(functional)?;
    let centring = match c
        .centring
        .as_deref()
        .unwrap_or("gamma")
        .to_ascii_lowercase()
        .as_str()
    {
        "gamma" => ferric_pbc::MeshCentring::Gamma,
        "mp" => ferric_pbc::MeshCentring::MonkhorstPack,
        other => {
            return Err(format!(
                "[cell] centring must be \"gamma\" or \"mp\", got {other:?}"
            ))
        }
    };
    Ok(Some((n, centring)))
}

/// Gamma-point meta-GGA: closed-shell RKS, SCAN / r2SCAN / TPSS, the SCAN0 /
/// TPSSh / M06-2X / r2SCAN0 hybrids and the range-separated LC-TMLYP (library
/// `check_gamma_rks_request`); the UKS and ROKS routes, the SCAN / r2SCAN /
/// TPSS and SCAN0 / TPSSh energy, force and stress on either J/K, and the
/// LC-TMLYP energy, force and stress on the dense-AFT J/K (the library request
/// gates; LC-TMLYP on RS-GDF and any other meta-GGA are refused by name).
/// Plan time.
fn check_gamma_meta_gga(
    route: PeriodicRoute,
    functional: Option<&str>,
    jk: &PeriodicJk,
) -> Result<(), String> {
    match functional {
        Some(f)
            if matches!(route, PeriodicRoute::Uks | PeriodicRoute::Roks)
                && ferric_pbc::dft::is_meta_gga_name(f) =>
        {
            let (gate, label) = if route == PeriodicRoute::Uks {
                (ferric_pbc::dft::check_gamma_uks_request(f, &[]), "UKS")
            } else {
                (ferric_pbc::dft::check_gamma_roks_request(f, &[]), "ROKS")
            };
            let rsgdf = matches!(jk, PeriodicJk::RsGdf { .. });
            gate.and_then(|()| ferric_pbc::dft::check_gamma_open_mgga_jk(f, label, rsgdf))
                .map_err(|e| format!("[dft] functional {f:?} at the Gamma point: {e}"))
        }
        Some(f) if route == PeriodicRoute::Rks && ferric_pbc::dft::is_meta_gga_name(f) => {
            ferric_pbc::dft::check_gamma_rks_request(f, &[], false)
                .map_err(|e| format!("[dft] functional {f:?} at the Gamma point: {e}"))
        }
        _ => Ok(()),
    }
}

/// Validate `[cell]` against the rest of the config and resolve it into a
/// [`PeriodicPlan`]. `Ok(None)` when there is no `[cell]`. `raw` is the same
/// file as a plain TOML value: which `[scf]` keys were WRITTEN decides between
/// the user's value and the periodic default (the Python bindings' 200
/// iterations, density_conv 1e-10, energy_conv 1e-12), which differ from the
/// molecular `[scf]` defaults.
pub fn periodic_plan(cfg: &Config, raw: &toml::Value) -> Result<Option<PeriodicPlan>, String> {
    use ferric_pbc::{EwaldStart, ExxDiv, KDrpaEnergy, Mp2Denominators};
    let Some(c) = cfg.cell.as_ref() else {
        return Ok(None);
    };
    let kind = cfg.method.kind.as_str();
    let task = cfg.method.task.as_str();
    let mult = cfg.molecule.multiplicity;
    let (route, functional) = periodic_route(kind, cfg.dft.functional.as_deref(), mult)?;

    // Molecule-level refusals shared by every periodic driver.
    if cfg.molecule.charge != 0 {
        return Err(format!(
            "[cell]: charged cell (charge = {}) is not supported: a periodic charged cell \
             needs a neutralising-background correction for the electrons that is not \
             implemented. Use a neutral cell.",
            cfg.molecule.charge
        ));
    }
    if route.closed_shell() && mult != 1 {
        return Err(format!(
            "[cell]: multiplicity {mult} requested, but the periodic {} driver is \
             closed-shell only; use method.kind = \"uhf\"/\"rohf\" (or \"ksdft\") for an \
             open-shell cell",
            route.label()
        ));
    }

    // Units.
    let unit_bohr = match c
        .unit
        .as_deref()
        .unwrap_or("angstrom")
        .to_ascii_lowercase()
        .as_str()
    {
        "angstrom" => false,
        "bohr" => true,
        other => {
            return Err(format!(
                "[cell] unit must be \"angstrom\" or \"bohr\", got {other:?}"
            ))
        }
    };
    let to_bohr = if unit_bohr { 1.0 } else { ANGSTROM_TO_BOHR };
    let mut lattice_bohr = [[0.0_f64; 3]; 3];
    for (i, row) in c.lattice.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("[cell] lattice[{i}][{j}] = {v} is not finite"));
            }
            lattice_bohr[i][j] = v * to_bohr;
        }
    }
    let omega_bohr = match c.omega {
        None => None,
        Some(w) => Some(cell_positive("omega", w)? / to_bohr),
    };

    let exxdiv = ExxDiv::parse_config_str(c.exxdiv.as_deref().unwrap_or("ewald"))
        .map_err(|e| format!("[cell] {e}"))?;

    // J/K builder, with the knobs only one of them reads.
    let rsgdf = match c
        .jk
        .as_deref()
        .unwrap_or("dense")
        .to_ascii_lowercase()
        .as_str()
    {
        "dense" => false,
        "rsgdf" => true,
        other => {
            return Err(format!(
                "[cell] jk must be \"dense\" or \"rsgdf\", got {other:?}"
            ))
        }
    };
    let jk = if rsgdf {
        if let Some(g) = c.max_eri_gb {
            return Err(format!(
                "[cell] max_eri_gb = {g} caps the dense AFT tensor and is ignored by jk = \
                 \"rsgdf\"; bound RS-GDF with [memory] budget_gb instead"
            ));
        }
        let Some(aux) = c.auxbasis.clone() else {
            return Err(
                "[cell] jk = \"rsgdf\" requires auxbasis (a bundled name such as \
                 \"cc-pvdz-ri\" or \"def2-universal-jkfit\"); there is no default aux basis"
                    .into(),
            );
        };
        PeriodicJk::RsGdf {
            auxbasis: aux,
            budget_bytes: cfg.memory.budget_bytes(),
            // Resolved below, once the mesh and the task are known.
            range_split: None,
            gdf_omega_bohr: resolve_gdf_omega(c.gdf_omega, rsgdf, to_bohr)?,
            // Set with the range split in `resolve_sr_knobs`.
            gdf_omega_auto: false,
        }
    } else {
        resolve_gdf_omega(c.gdf_omega, rsgdf, to_bohr)?;
        if c.auxbasis.is_some() {
            return Err(
                "[cell] auxbasis is only used by jk = \"rsgdf\"; jk = \"dense\" would ignore \
                 it. Set jk = \"rsgdf\" or drop auxbasis."
                    .into(),
            );
        }
        let max_eri_bytes = match c.max_eri_gb {
            None => ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_MAX_BYTES,
            Some(g) => ferric_core::memory::gib_to_bytes(cell_positive("max_eri_gb", g)?),
        };
        PeriodicJk::Dense { max_eri_bytes }
    };

    // k-point mesh.
    let kmesh = resolve_kmesh(c, route, functional.as_deref(), &jk)?;
    let kpoints = kmesh.is_some();

    // Open-shell Ewald start.
    let ewald_start = match (&c.ewald_start, route.open_shell(), exxdiv) {
        (None, _, _) => EwaldStart::Staged,
        (Some(v), false, _) => {
            return Err(format!(
                "[cell] ewald_start = {v:?} applies to the open-shell SCF routes only; the \
                 {} route would ignore it",
                route.label()
            ))
        }
        (Some(v), true, ExxDiv::None) => {
            return Err(format!(
                "[cell] ewald_start = {v:?} only applies to exxdiv = \"ewald\"; exxdiv = \
                 \"none\" would ignore it"
            ))
        }
        (Some(v), true, ExxDiv::Ewald) => {
            EwaldStart::parse_config_str(v).map_err(|e| format!("[cell] {e}"))?
        }
    };

    // Correlation knobs.
    let only_corr = |name: &str, given: bool| -> Result<(), String> {
        if given && !route.correlated() {
            Err(format!(
                "[cell] {name} is read by periodic rimp2 / pdep-rpa only; the {} route would \
                 ignore it",
                route.label()
            ))
        } else {
            Ok(())
        }
    };
    only_corr("denominators", c.denominators.is_some())?;
    only_corr("frozen_core", c.frozen_core.is_some())?;
    let denominators = match (&c.denominators, route.correlated()) {
        (Some(d), _) => {
            Some(Mp2Denominators::parse_config_str(d).map_err(|e| format!("[cell] {e}"))?)
        }
        (None, true) => {
            return Err(format!(
                "[cell] denominators is REQUIRED for periodic {}: \"shifted\" (Madelung-shifted \
                 occupied energies, the physical convention) or \"unshifted\". There is no \
                 default convention.",
                route.label()
            ))
        }
        (None, false) => None,
    };
    if (c.quad_points.is_some() || c.drpa_energy.is_some()) && route != PeriodicRoute::Drpa {
        return Err(format!(
            "[cell] quad_points / drpa_energy are read by periodic pdep-rpa only; the {} \
             route would ignore them",
            route.label()
        ));
    }
    if c.drpa_energy.is_some() && !kpoints {
        return Err(
            "[cell] drpa_energy selects the k-point dRPA energy construction and requires \
             kmesh; the Gamma-point dRPA would ignore it"
                .into(),
        );
    }
    let drpa_energy = match c
        .drpa_energy
        .as_deref()
        .unwrap_or("quadrature")
        .to_ascii_lowercase()
        .as_str()
    {
        "quadrature" => KDrpaEnergy::Quadrature,
        "plasmon" => KDrpaEnergy::Plasmon,
        "second-order" => KDrpaEnergy::SecondOrder,
        other => {
            return Err(format!(
                "[cell] drpa_energy must be \"quadrature\", \"plasmon\" or \"second-order\", \
                 got {other:?}"
            ))
        }
    };
    if let Some(q) = c.quad_points {
        if q == 0 {
            return Err("[cell] quad_points must be >= 1".into());
        }
        if !kpoints && !rsgdf {
            return Err(format!(
                "[cell] quad_points = {q} is ignored by the Gamma-point jk = \"dense\" dRPA \
                 (the exact plasmon formula has no frequency quadrature); drop it or use \
                 jk = \"rsgdf\""
            ));
        }
        if kpoints && drpa_energy != KDrpaEnergy::Quadrature {
            return Err(format!(
                "[cell] quad_points = {q} is only used by drpa_energy = \"quadrature\""
            ));
        }
    }

    // Kohn-Sham grid knobs.
    if !route.kohn_sham()
        && (c.n_radial.is_some()
            || c.n_angular.is_some()
            || c.neighbour_cutoff.is_some()
            || c.neighbour_switch.is_some())
    {
        return Err(format!(
            "[cell] n_radial / n_angular / neighbour_cutoff / neighbour_switch set the periodic \
             XC grid and are \
             read by Kohn-Sham routes only; the {} route would ignore them",
            route.label()
        ));
    }
    let neighbour_cutoff_bohr = match c.neighbour_cutoff {
        None => None,
        Some(d) => Some(cell_positive("neighbour_cutoff", d)? * to_bohr),
    };
    let neighbour_switch_bohr = match c.neighbour_switch {
        None => 0.0,
        Some(w) if w.is_finite() && w >= 0.0 => w * to_bohr,
        Some(w) => {
            return Err(format!(
                "[cell] neighbour_switch must be finite and >= 0, got {w}"
            ))
        }
    };

    // SCF thresholds: the user's value where WRITTEN, else the periodic default.
    if let Some(g) = c.grad_conv {
        if !kpoints {
            return Err(format!(
                "[cell] grad_conv = {g} is a k-point SCF threshold; the Gamma-point SCF would \
                 ignore it (it converges on [scf] density_conv)"
            ));
        }
        cell_positive("grad_conv", g)?;
    }
    let optimize = match task {
        "energy" => false,
        "optimize" => {
            if route.correlated() {
                return Err(format!(
                    "method.task = \"optimize\" with [cell] is implemented for the SCF routes \
                     (rhf, uhf, rohf, ksdft at the Gamma point; rhf, uhf, rohf, ksdft at a \
                     k-point mesh) only: periodic {} has no analytic gradient",
                    route.label()
                ));
            }
            check_optimize_gate(route, functional.as_deref(), kpoints, rsgdf)?;
            if let Some(s) = cfg.optimize.coordinates.as_deref() {
                if parse_coord_system(s)? != ferric_scf::optimize::CoordSystem::Cartesian {
                    return Err(
                        "[optimize] coordinates: periodic optimization is Cartesian only \
                         (internal coordinates are not periodic-aware)"
                            .into(),
                    );
                }
            }
            if cfg.optimize.scf_warm_start == Some(true) && !periodic_warm_start(route, kpoints) {
                return Err(format!(
                    "[optimize] scf_warm_start = true: the periodic optimizer warm-starts the \
                     k-point RHF and RKS SCFs only (each step from the previous step's D(k)); \
                     this {} run ({}) solves each step's SCF from its own guess. Remove the key \
                     or set it to false",
                    route.label(),
                    if kpoints {
                        "k-point mesh"
                    } else {
                        "Gamma point"
                    }
                ));
            }
            true
        }
        other => {
            return Err(format!(
                "method.task = \"{other}\" is not implemented for periodic systems ([cell] is \
                 present); use \"energy\" (or \"optimize\" for a Gamma-point SCF route)"
            ))
        }
    };
    let (jk, (sr_column_rotation, sr_column_rotation_note)) =
        resolve_sr_knobs(c, jk, rsgdf, kpoints, optimize)?;
    if optimize {
        check_split_deriv_request(
            route,
            functional.as_deref(),
            &jk,
            kpoints,
            ferric_pbc::kxcgrad::Deriv::Force,
            "method.task = \"optimize\" with [cell] range_split",
        )?;
    }
    periodic_raw_key_check(raw, route, kpoints, rsgdf, optimize)?;
    let cell_relax = resolve_cell_relax(cfg, route, functional.as_deref(), kpoints, &jk)?;
    let stress = resolve_stress(
        c.stress,
        route,
        functional.as_deref(),
        kpoints,
        optimize,
        cell_relax.is_some(),
        &jk,
    )?;
    let PeriodicScfKnobs {
        max_iter,
        max_iter_explicit,
        density_conv,
        energy_conv,
        level_shift,
    } = periodic_scf_knobs(cfg, raw)?;

    Ok(Some(PeriodicPlan {
        route,
        functional,
        lattice_bohr,
        unit_bohr,
        omega_bohr,
        exxdiv,
        jk,
        kmesh,
        ewald_start,
        denominators,
        frozen_core: c.frozen_core.unwrap_or(0),
        quad_points: c.quad_points,
        drpa_energy,
        max_iter,
        max_iter_explicit,
        density_conv,
        energy_conv,
        grad_conv: c
            .grad_conv
            .unwrap_or(ferric_pbc::KScfConfig::default().grad_conv),
        level_shift,
        n_radial: c
            .n_radial
            .unwrap_or(ferric_pbc::dft::DEFAULT_PERIODIC_N_RADIAL),
        n_angular: c
            .n_angular
            .unwrap_or(ferric_pbc::dft::DEFAULT_PERIODIC_N_ANGULAR),
        neighbour_cutoff_bohr,
        neighbour_switch_bohr,
        sr_column_rotation,
        sr_column_rotation_note,
        optimize,
        cell_relax,
        stress,
    }))
}

#[cfg(test)]
mod cell_tests {
    use super::*;

    /// `load_config` minus the file read: typed parse, then the periodic plan.
    fn plan(src: &str) -> Result<Option<PeriodicPlan>, String> {
        let cfg: Config = toml::from_str(src).map_err(|e| e.to_string())?;
        let raw: toml::Value = toml::from_str(src).map_err(|e| e.to_string())?;
        periodic_plan(&cfg, &raw)
    }

    fn err(src: &str) -> String {
        match plan(src) {
            Ok(_) => panic!("config was accepted but must be refused:\n{src}"),
            Err(e) => e,
        }
    }

    fn ok(src: &str) -> PeriodicPlan {
        match plan(src) {
            Ok(Some(p)) => p,
            Ok(None) => panic!("[cell] present but no plan resolved:\n{src}"),
            Err(e) => panic!("config must be accepted, got: {e}\n{src}"),
        }
    }

    const LDA: &str = "[dft]\nfunctional = \"LDA\"";

    /// The section `kind` cannot run without: a functional for `ksdft`.
    fn required(kind: &str) -> &'static str {
        if kind == "ksdft" {
            LDA
        } else {
            ""
        }
    }

    /// H2 in a 4 Bohr cube, method kind and extra lines substituted.
    fn h2(kind: &str, cell_extra: &str, extra: &str) -> String {
        format!(
            r#"
[molecule]
xyz = "testdata/molecules/h2.xyz"
[basis]
name = "sto-3g"
[method]
kind = "{kind}"
[cell]
unit = "bohr"
lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
{cell_extra}
{extra}
"#
        )
    }

    #[test]
    fn no_cell_section_means_no_plan() {
        let src = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "ccsd"
"#;
        assert!(plan(src).unwrap().is_none());
    }

    #[test]
    fn gamma_rhf_defaults_mirror_the_python_bindings() {
        let p = ok(&h2("rhf", "", ""));
        assert_eq!(p.route, PeriodicRoute::Rhf);
        assert!(p.kmesh.is_none());
        assert_eq!(p.exxdiv, ferric_pbc::ExxDiv::Ewald);
        assert!(matches!(p.jk, PeriodicJk::Dense { .. }));
        assert_eq!(p.lattice_bohr[0][0], 4.0);
        assert_eq!((p.max_iter, p.density_conv), (200, 1e-10));
    }

    #[test]
    fn angstrom_is_the_default_unit() {
        let src = h2("rhf", "", "").replace("unit = \"bohr\"\n", "");
        let p = ok(&src);
        assert!((p.lattice_bohr[1][1] - 4.0 * ANGSTROM_TO_BOHR).abs() < 1e-12);
        assert!(!p.unit_bohr);
    }

    #[test]
    fn bad_unit_errors() {
        let e = err(&h2("rhf", "", "").replace("\"bohr\"", "\"nm\""));
        assert!(e.contains("unit"), "{e}");
    }

    #[test]
    fn kmesh_rhf_resolves_the_mesh() {
        let p = ok(&h2("rhf", "kmesh = [2, 2, 2]", ""));
        let (n, c) = p.kmesh.expect("kmesh");
        assert_eq!(n, [2, 2, 2]);
        assert_eq!(c, ferric_pbc::MeshCentring::Gamma);
        assert_eq!(p.energy_conv, 1e-12);
    }

    #[test]
    fn unknown_cell_key_errors() {
        let e = err(&h2("rhf", "exxdivv = \"ewald\"", ""));
        assert!(e.contains("exxdivv"), "{e}");
    }

    #[test]
    fn lattice_must_be_three_by_three() {
        let src = h2("rhf", "", "").replace(
            "lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]",
            "lattice = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]]",
        );
        err(&src);
    }

    #[test]
    fn bad_exxdiv_errors() {
        let e = err(&h2("rhf", "exxdiv = \"madelung\"", ""));
        assert!(e.contains("exxdiv"), "{e}");
        assert_eq!(
            ok(&h2("rhf", "exxdiv = \"none\"", "")).exxdiv,
            ferric_pbc::ExxDiv::None
        );
    }

    /// (kind, extra TOML, triplet?, fragments the refusal must contain).
    /// The open-shell routes take SCAN / r2SCAN / TPSS only.
    type KmeshRefusal = (&'static str, &'static str, bool, &'static [&'static str]);
    const PBE: &str = "[dft]\nfunctional = \"PBE\"";
    const SCAN: &str = "[dft]\nfunctional = \"SCAN\"";
    const SCAN0: &str = "[dft]\nfunctional = \"SCAN0\"";
    const HSE: &str = "[dft]\nfunctional = \"HSE06\"";
    const TPSS: &str = "[dft]\nfunctional = \"TPSS\"";
    const RAW_TPSS: &str = "[dft]\nfunctional = \"MGGA_X_TPSS\"";
    const KMESH_REFUSALS: &[KmeshRefusal] = &[
        // Other meta-GGAs stay refused on the UKS route.
        (
            "uhf",
            "[dft]\nfunctional = \"MGGA_X_TPSS\"",
            false,
            &["kmesh", "meta-GGA", "SCAN / r2SCAN / TPSS"],
        ),
    ];

    /// Error text for a k-mesh run of `kind` with `extra` TOML.
    fn kmesh_refusal(kind: &str, extra: &str, triplet: bool) -> String {
        let src = h2(kind, "kmesh = [2, 2, 2]", extra);
        let mol = "[molecule]\n";
        err(&match triplet {
            true => src.replace(mol, &format!("{mol}multiplicity = 3\n")),
            false => src,
        })
    }

    #[test]
    fn kmesh_with_an_unsupported_method_errors() {
        for &(kind, extra, triplet, frags) in KMESH_REFUSALS {
            let e = kmesh_refusal(kind, extra, triplet);
            for f in frags {
                assert!(e.contains(f), "{kind} {extra:?} missing {f:?}: {e}");
            }
        }
    }

    #[test]
    fn kmesh_open_shell_routes_and_meta_gga_resolve() {
        for (kind, extra, triplet, route) in [
            ("rohf", "", false, PeriodicRoute::Rohf),
            ("uhf", PBE, false, PeriodicRoute::Uks),
            ("rohf", PBE, false, PeriodicRoute::Roks),
            ("ksdft", PBE, true, PeriodicRoute::Uks),
            ("ksdft", SCAN, false, PeriodicRoute::Rks),
            ("ksdft", TPSS, false, PeriodicRoute::Rks),
            // Open-shell SCAN / r2SCAN and range-separated hybrid ENERGIES.
            ("uhf", SCAN, false, PeriodicRoute::Uks),
            ("ksdft", SCAN, true, PeriodicRoute::Uks),
            ("uhf", HSE, false, PeriodicRoute::Uks),
            ("ksdft", HSE, true, PeriodicRoute::Uks),
            // Open-shell TPSS (issue #492).
            ("uhf", TPSS, false, PeriodicRoute::Uks),
            ("ksdft", TPSS, true, PeriodicRoute::Uks),
            ("rohf", TPSS, false, PeriodicRoute::Roks),
            // ROKS range-separated hybrid and SCAN ENERGY (issue #498).
            ("rohf", SCAN, false, PeriodicRoute::Roks),
            ("rohf", HSE, false, PeriodicRoute::Roks),
        ] {
            let mut src = h2(kind, "kmesh = [1, 1, 2]", extra);
            if triplet {
                src = src.replace("[molecule]\n", "[molecule]\nmultiplicity = 3\n");
            }
            let p = ok(&src);
            assert_eq!(p.route, route, "{kind} {extra}");
            assert!(p.kmesh.is_some());
        }
    }

    #[test]
    fn kmesh_ksdft_resolves_to_krks() {
        for (kind, extra) in [
            ("ksdft", LDA),
            ("ksdft", "[dft]\nfunctional = \"PBE0\""),
            ("rhf", "[dft]\nfunctional = \"PBE\""),
            ("ksdft", HSE),
        ] {
            let p = ok(&h2(kind, "kmesh = [1, 1, 2]", extra));
            assert_eq!(p.route, PeriodicRoute::Rks, "{kind} {extra}");
            assert!(p.kmesh.is_some());
        }
    }

    #[test]
    fn non_periodic_method_kinds_error_naming_the_method() {
        for kind in ["ccsd", "gw", "lmp2", "scs-mp2"] {
            let e = err(&h2(kind, "", ""));
            assert!(
                e.contains(&format!("\"{kind}\"")) && e.contains("not implemented for periodic"),
                "{kind}: {e}"
            );
        }
    }

    /// `[cell] neighbour_switch`: absent = 0 (hard cutoff), converted from
    /// `unit`, refused when negative/non-finite and on non-KS routes.
    #[test]
    fn neighbour_switch_resolves_and_is_refused_where_unread() {
        assert_eq!(ok(&h2("ksdft", "", LDA)).neighbour_switch_bohr, 0.0);
        let p = ok(&h2("ksdft", "neighbour_switch = 1.5", LDA));
        assert_eq!(p.neighbour_switch_bohr, 1.5);
        let ang = h2("ksdft", "neighbour_switch = 1.0", LDA).replace("unit = \"bohr\"\n", "");
        assert!(
            (ok(&ang).neighbour_switch_bohr - ferric_core::units::ANGSTROM_TO_BOHR).abs() < 1e-12
        );
        assert!(err(&h2("ksdft", "neighbour_switch = -1.0", LDA)).contains("neighbour_switch"));
        assert!(err(&h2("rhf", "neighbour_switch = 1.0", "")).contains("neighbour_switch"));
    }

    /// `[cell] n_angular` carries any Lebedev order to the periodic grid,
    /// including the refinement orders above 590.
    #[test]
    fn cell_n_angular_takes_the_refinement_orders() {
        assert_eq!(ok(&h2("ksdft", "", LDA)).n_angular, 302);
        for n_ang in [974, 1202] {
            let p = ok(&h2("ksdft", &format!("n_angular = {n_ang}"), LDA));
            assert_eq!((p.n_radial, p.n_angular), (75, n_ang));
        }
    }

    #[test]
    fn functional_promotes_to_kohn_sham_routes() {
        let f = "[dft]\nfunctional = \"PBE\"";
        assert_eq!(ok(&h2("rhf", "", f)).route, PeriodicRoute::Rks);
        assert_eq!(ok(&h2("ksdft", "", LDA)).route, PeriodicRoute::Rks);
        assert_eq!(ok(&h2("ksdft", "", LDA)).functional.as_deref(), Some("LDA"));
        assert!(err(&h2("ksdft", "", "")).contains("needs a functional"));
    }

    #[test]
    fn correlation_requires_denominators_and_rejects_them_elsewhere() {
        let e = err(&h2("rimp2", "", ""));
        assert!(e.contains("denominators"), "{e}");
        let p = ok(&h2("rimp2", "denominators = \"shifted\"", ""));
        assert_eq!(p.route, PeriodicRoute::Mp2);
        let e = err(&h2("rhf", "denominators = \"shifted\"", ""));
        assert!(e.contains("denominators"), "{e}");
        let e = err(&h2("rimp2", "denominators = \"shiftd\"", ""));
        assert!(e.contains("shifted"), "{e}");
    }

    #[test]
    fn molecular_correlation_sections_are_refused() {
        let e = err(&h2(
            "rimp2",
            "denominators = \"shifted\"",
            "[mp2]\nfrozen_core = 0",
        ));
        assert!(e.contains("[mp2]"), "{e}");
    }

    #[test]
    fn scf_keys_the_path_ignores_are_refused() {
        // Gamma reads density_conv, not energy_conv; k-point the reverse.
        err(&h2("rhf", "", "[scf]\nenergy_conv = 1e-9"));
        err(&h2(
            "rhf",
            "kmesh = [1, 1, 2]",
            "[scf]\ndensity_conv = 1e-9",
        ));
        err(&h2("rhf", "", "[scf]\nk_builder = \"link\""));
        let p = ok(&h2("rhf", "", "[scf]\nmax_iter = 50\ndensity_conv = 1e-8"));
        assert_eq!((p.max_iter, p.density_conv), (50, 1e-8));
    }

    #[test]
    fn jk_knobs_are_path_specific() {
        err(&h2("rhf", "jk = \"rsgdf\"", ""));
        err(&h2("rhf", "auxbasis = \"cc-pvdz-ri\"", ""));
        err(&h2(
            "rhf",
            "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nmax_eri_gb = 1.0",
            "",
        ));
        err(&h2("rhf", "", "[memory]\nbudget_gb = 2.0"));
        err(&h2("rhf", "jk = \"fft\"", ""));
        let p = ok(&h2(
            "rhf",
            "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"",
            "[memory]\nbudget_gb = 2.0",
        ));
        assert!(matches!(p.jk, PeriodicJk::RsGdf { .. }));
    }

    #[test]
    fn charged_and_open_shell_closed_routes_are_refused() {
        let e = err(&h2("rhf", "", "").replace("xyz = ", "charge = 1\nxyz = "));
        assert!(e.contains("charged"), "{e}");
        let e = err(&h2("rhf", "", "").replace("xyz = ", "multiplicity = 3\nxyz = "));
        assert!(e.contains("multiplicity"), "{e}");
        let p = ok(&h2("ksdft", "", LDA).replace("xyz = ", "multiplicity = 3\nxyz = "));
        assert_eq!(p.route, PeriodicRoute::Uks);
    }

    /// Unset knobs are those of the periodic crate, at Gamma and on a mesh.
    #[test]
    fn unset_periodic_knobs_are_the_library_defaults() {
        let p = ok(&h2("ksdft", "", LDA));
        let gamma = ferric_pbc::GammaUhfConfig::default().scf;
        assert_eq!(p.max_iter, gamma.max_iter);
        assert_eq!(p.density_conv, gamma.density_conv);
        let k = ferric_pbc::KScfConfig::default();
        assert_eq!(p.max_iter, k.max_iter);
        assert_eq!(p.energy_conv, k.energy_conv);
        assert_eq!(p.grad_conv, k.grad_conv);
        let grid = ferric_pbc::dft::PeriodicGridConfig::default();
        assert_eq!((p.n_radial, p.n_angular), (grid.n_radial, grid.n_angular));
        assert!(matches!(
            p.jk,
            PeriodicJk::Dense { max_eri_bytes }
                if max_eri_bytes == ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_MAX_BYTES
        ));
    }

    #[test]
    fn ewald_start_is_open_shell_and_ewald_only() {
        err(&h2("rhf", "ewald_start = \"direct\"", ""));
        err(&h2(
            "uhf",
            "exxdiv = \"none\"\newald_start = \"direct\"",
            "",
        ));
        err(&h2("uhf", "ewald_start = \"sideways\"", ""));
        let p = ok(&h2("uhf", "ewald_start = \"direct\"", ""));
        assert_eq!(p.ewald_start, ferric_pbc::EwaldStart::Direct);
    }

    #[test]
    fn drpa_knobs_are_route_and_mesh_specific() {
        let d = "denominators = \"shifted\"";
        // Gamma dense dRPA has no quadrature.
        err(&h2("pdep-rpa", &format!("{d}\nquad_points = 20"), ""));
        // drpa_energy is the k-point construction.
        err(&h2(
            "pdep-rpa",
            &format!("{d}\ndrpa_energy = \"plasmon\""),
            "",
        ));
        err(&h2(
            "pdep-rpa",
            &format!("{d}\nkmesh = [1, 1, 2]\ndrpa_energy = \"plasmon\"\nquad_points = 20"),
            "",
        ));
        let p = ok(&h2(
            "pdep-rpa",
            &format!("{d}\nkmesh = [1, 1, 2]\ndrpa_energy = \"plasmon\""),
            "",
        ));
        assert_eq!(p.drpa_energy, ferric_pbc::KDrpaEnergy::Plasmon);
    }

    /// `h2` with `task = "optimize"`.
    fn opt(kind: &str, cell: &str, extra: &str) -> String {
        h2(kind, cell, extra).replace("kind = ", "task = \"optimize\"\nkind = ")
    }

    /// `[optimize] cell` text appended to an optimize input.
    fn vc(kind: &str, cell: &str, extra: &str, optimize: &str) -> String {
        format!("{}\n[optimize]\n{optimize}\n", opt(kind, cell, extra))
    }

    /// The `[optimize] cell` / `pressure` / `stress_thresh` keys are strict:
    /// every value is resolved or refused by name, never ignored.
    #[test]
    fn variable_cell_keys_are_strict() {
        use ferric_pbc::cellopt::CellMode;
        let p = ok(&vc("rhf", "", "", "cell = \"full\""));
        let cr = p.cell_relax.as_ref().expect("variable cell");
        assert_eq!(cr.mode, CellMode::Full);
        assert_eq!(
            (cr.pressure_gpa, cr.stress_thresh_gpa),
            (0.0, DEFAULT_STRESS_THRESH_GPA)
        );
        let p = ok(&vc(
            "rhf",
            "",
            "",
            "cell = \"Isotropic\"\npressure = -2.5\nstress_thresh = 0.01",
        ));
        let cr = p.cell_relax.as_ref().expect("variable cell");
        assert_eq!(cr.mode, CellMode::Isotropic);
        assert_eq!((cr.pressure_gpa, cr.stress_thresh_gpa), (-2.5, 0.01));
        // "fixed" and absent are the fixed-lattice optimize.
        assert!(ok(&vc("rhf", "", "", "cell = \"fixed\""))
            .cell_relax
            .is_none());
        assert!(ok(&opt("rhf", "", "")).cell_relax.is_none());
        // The knobs the fixed lattice would ignore are refused.
        for key in ["pressure = 5", "stress_thresh = 0.2"] {
            for cell in ["", "cell = \"fixed\"\n"] {
                let e = err(&vc("rhf", "", "", &format!("{cell}{key}")));
                assert!(
                    e.starts_with("[optimize] ")
                        && e.contains("is read only by a variable-cell optimization"),
                    "{key}: {e}"
                );
            }
        }
        let e = err(&vc("rhf", "", "", "cell = \"shear\""));
        assert_eq!(
            e,
            "[optimize] cell must be \"fixed\", \"full\" or \"isotropic\", got \"shear\""
        );
        for bad in ["0.0", "-1.0", "nan", "inf"] {
            let e = err(&vc(
                "rhf",
                "",
                "",
                &format!("cell = \"full\"\nstress_thresh = {bad}"),
            ));
            assert!(
                e.contains("stress_thresh must be finite and > 0"),
                "{bad}: {e}"
            );
        }
        for bad in ["nan", "inf"] {
            let e = err(&vc(
                "rhf",
                "",
                "",
                &format!("cell = \"full\"\npressure = {bad}"),
            ));
            assert!(
                e.contains("[optimize] pressure must be finite"),
                "{bad}: {e}"
            );
        }
        // Not an optimization: the whole [optimize] section is not read.
        let e = err(&format!(
            "{}\n[optimize]\ncell = \"full\"\n",
            h2("rhf", "", "")
        ));
        assert!(e.contains("[optimize] is not read by the periodic"), "{e}");
        // A molecule has no lattice: each key needs [cell].
        for key in [
            "cell = \"full\"",
            "cell = \"fixed\"",
            "pressure = 1.0",
            "stress_thresh = 0.1",
        ] {
            let src = format!(
                "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"rhf\"\ntask = \"optimize\"\n[optimize]\n{key}\n"
            );
            let mut cfg: Config = toml::from_str(&src).unwrap();
            let e = validate_loaded(&mut cfg, &src).unwrap_err();
            assert!(
                e.contains("relaxes the lattice of a periodic cell and needs a [cell] section"),
                "{key}: {e}"
            );
        }
        // The stress of an optimization is used (and printed) only with a
        // variable cell: at a fixed lattice `[cell] stress = true` is refused,
        // naming the key that does what it was probably after.
        let e = err(&opt("rhf", "stress = true", ""));
        assert!(
            e.starts_with("[cell] stress = true is not available with method.task = \"optimize\" at a fixed lattice")
                && e.contains("[optimize] cell = \"full\" or \"isotropic\""),
            "{e}"
        );
        let p = ok(&vc("rhf", "stress = true", "", "cell = \"full\""));
        assert!(p.stress && p.optimize && p.cell_relax.is_some());
    }

    /// A variable-cell optimization needs BOTH the analytic force and the
    /// analytic stress of its route, through the library's own gates: over every
    /// route, J/K, mesh and a range of functionals it resolves exactly when the
    /// fixed-lattice optimize AND the `[cell] stress = true` energy run both do,
    /// and a route with a force but no stress is refused with the stress gate's
    /// own sentence.
    #[test]
    fn variable_cell_needs_force_and_stress_over_every_route() {
        let rs = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
        let split = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nrange_split = true";
        let mut force_without_stress = Vec::new();
        let mut n_ok = 0;
        for (kind, f) in [
            ("rhf", ""),
            ("uhf", ""),
            ("rohf", ""),
            ("ksdft", "LDA"),
            ("ksdft", "PBE"),
            ("ksdft", "PBE0"),
            ("ksdft", "SCAN"),
            ("ksdft", "r2SCAN"),
            ("ksdft", "TPSS"),
            ("ksdft", "SCAN0"),
            ("ksdft", "TPSSh"),
            ("ksdft", "HSE06"),
            ("ksdft", "HYB_GGA_XC_CAM_B3LYP"),
            ("ksdft", "HYB_GGA_XC_WB97X"),
            ("ksdft", "LC-TMLYP"),
            ("uhf", "PBE"),
            ("uhf", "SCAN"),
            ("uhf", "SCAN0"),
            ("uhf", "HSE06"),
            ("rohf", "PBE"),
            ("rohf", "SCAN"),
            ("rohf", "SCAN0"),
            ("rohf", "HSE06"),
        ] {
            let dft = if f.is_empty() {
                String::new()
            } else {
                format!("[dft]\nfunctional = \"{f}\"")
            };
            for jk in ["", rs, split] {
                for km in ["", "kmesh = [1, 1, 2]"] {
                    let cell = format!("{jk}\n{km}");
                    let force = plan(&opt(kind, &cell, &dft)).is_ok();
                    let stress = plan(&h2(kind, &format!("{cell}\nstress = true"), &dft)).is_ok();
                    let both = plan(&vc(kind, &cell, &dft, "cell = \"full\""));
                    let iso = plan(&vc(kind, &cell, &dft, "cell = \"isotropic\"\npressure = 5"));
                    assert_eq!(
                        both.is_ok(),
                        force && stress,
                        "{kind} {f:?} [{cell}]: force {force}, stress {stress}, variable cell {both:?}"
                    );
                    assert_eq!(both.is_ok(), iso.is_ok(), "{kind} {f:?} [{cell}] isotropic");
                    if let Ok(Some(p)) = &both {
                        assert!(p.optimize && p.cell_relax.is_some(), "{kind} {f:?}");
                        n_ok += 1;
                    }
                    if force && !stress {
                        let e = err(&vc(kind, &cell, &dft, "cell = \"full\""));
                        assert!(
                            e.starts_with("[optimize] cell = \"full\" (the variable-cell"),
                            "{e}"
                        );
                        force_without_stress.push(format!("{kind} {f:?} [{cell}]: {e}"));
                    }
                }
            }
        }
        eprintln!("{n_ok} variable-cell routes resolved");
        eprintln!("force without stress ({}):", force_without_stress.len());
        for l in &force_without_stress {
            eprintln!("  {l}");
        }
        assert!(n_ok > 20);
    }

    /// Gamma-point meta-GGA (issues #355, #492): SCAN / r2SCAN / TPSS energies
    /// resolve and optimize passes the plan on the dense J (the force is the
    /// 1x1x1 route) and with `jk = "rsgdf"` (the routed RS-GDF force), and any
    /// other meta-GGA is refused at plan time.
    #[test]
    fn gamma_meta_gga_gates() {
        let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
        for f in ["SCAN", "r2SCAN", "TPSS"] {
            let dft = format!("[dft]\nfunctional = \"{f}\"");
            assert_eq!(ok(&h2("ksdft", "", &dft)).route, PeriodicRoute::Rks, "{f}");
            assert!(ok(&opt("ksdft", "", &dft)).optimize, "{f}");
            assert!(ok(&opt("ksdft", rsgdf, &dft)).optimize, "{f} rsgdf");
        }
        let e = err(&h2("ksdft", "", "[dft]\nfunctional = \"MGGA_X_TPSS\""));
        assert!(
            e.contains("Gamma point") && e.contains("only the validated SCAN / r2SCAN / TPSS"),
            "{e}"
        );
        // GGA optimize is untouched.
        assert!(ok(&opt("ksdft", "", "[dft]\nfunctional = \"PBE\"")).optimize);
        // Open-shell (UKS, ROKS) Gamma SCAN: the energy resolves on either J/K
        // (#498 dense, #492 RS-GDF) and so does optimize (the force is the
        // routed 1x1x1 UKS / ROKS force on the SCF's own J); the SCAN0 hybrid
        // runs on either J/K since #731 and the LC-TMLYP hybrid energy stays
        // dense-AFT only (refused on RS-GDF by name).
        let scan0 = "[dft]\nfunctional = \"SCAN0\"";
        let lc = "[dft]\nfunctional = \"HYB_MGGA_XC_LC_TMLYP\"";
        for (kind, route, label) in [
            ("uhf", PeriodicRoute::Uks, "UKS"),
            ("ksdft", PeriodicRoute::Uks, "UKS"),
            ("rohf", PeriodicRoute::Roks, "ROKS"),
        ] {
            let triplet = |src: String| match kind {
                "ksdft" => src.replace("[molecule]\n", "[molecule]\nmultiplicity = 3\n"),
                _ => src,
            };
            assert_eq!(ok(&triplet(h2(kind, "", SCAN))).route, route, "{kind}");
            assert_eq!(
                ok(&triplet(h2(kind, rsgdf, SCAN))).route,
                route,
                "{kind} rsgdf"
            );
            assert!(
                ok(&triplet(opt(kind, "", SCAN))).optimize,
                "{kind} optimize"
            );
            assert!(
                ok(&triplet(opt(kind, rsgdf, SCAN))).optimize,
                "{kind} optimize rsgdf"
            );
            for src in [
                triplet(h2(kind, "", scan0)),
                triplet(h2(kind, rsgdf, scan0)),
            ] {
                assert_eq!(ok(&src).route, route, "{kind} SCAN0");
            }
            assert!(
                ok(&triplet(opt(kind, rsgdf, scan0))).optimize,
                "{kind} SCAN0 optimize rsgdf"
            );
            assert_eq!(
                ok(&triplet(h2(kind, "", lc))).route,
                route,
                "{kind} LC-TMLYP"
            );
            assert!(
                ok(&triplet(opt(kind, "", lc))).optimize,
                "{kind} LC-TMLYP optimize"
            );
            for src in [triplet(h2(kind, rsgdf, lc)), triplet(opt(kind, rsgdf, lc))] {
                let e = err(&src);
                assert!(
                    e.contains("Gamma point")
                        && e.contains(&format!(
                            "Gamma-point {label} meta-GGA energy is validated on the dense-AFT J/K only"
                        )),
                    "{kind} LC-TMLYP rsgdf: {e}"
                );
            }
        }
    }

    /// `[scf] level_shift` on the periodic path (#356): read by the k-point
    /// ROHF / ROKS routes only (where it overrides the solver's automatic
    /// hybrid shift), strictly validated, refused everywhere else by name.
    #[test]
    fn periodic_level_shift_is_kpoint_restricted_open_shell_only() {
        let pbe0 = "[dft]\nfunctional = \"PBE0\"";
        let km = "kmesh = [1, 1, 2]";
        let with = |f: &str, v: &str| format!("{f}\n[scf]\nlevel_shift = {v}");
        let p = ok(&h2("rohf", km, pbe0));
        assert!(p.route == PeriodicRoute::Roks && p.level_shift.is_none());
        let p = ok(&h2("rohf", km, &with(pbe0, "0.0")));
        assert!(p.route == PeriodicRoute::Roks && p.level_shift == Some(0.0));
        let p = ok(&h2("rohf", km, &with("", "0.1")));
        assert!(p.route == PeriodicRoute::Rohf && p.level_shift == Some(0.1));
        for v in ["-0.1", "nan", "inf"] {
            let e = err(&h2("rohf", km, &with(pbe0, v)));
            assert!(
                e.contains("level_shift must be finite and >= 0"),
                "{v}: {e}"
            );
        }
        for (kind, cell) in [("rohf", ""), ("uhf", km), ("rhf", km)] {
            let e = err(&h2(kind, cell, &with(pbe0, "0.05")));
            assert!(
                e.contains("[scf] level_shift is not read by the periodic"),
                "{kind} {cell}: {e}"
            );
        }
    }

    /// Gamma-point range-separated hybrids: the UKS and ROKS energies
    /// resolve; the RKS, UKS and ROKS optimize run on either J/K (#498);
    /// an unvalidated functional (wB97X) is refused by name at plan time and
    /// `range_split` partitions the exchange's full-Coulomb fit.
    #[test]
    fn gamma_open_shell_rsh_gates() {
        let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
        for (kind, route) in [("uhf", PeriodicRoute::Uks), ("rohf", PeriodicRoute::Roks)] {
            let p = ok(&h2(kind, "", HSE));
            assert!(p.route == route && p.kmesh.is_none(), "{kind}");
            assert_eq!(ok(&h2(kind, rsgdf, HSE)).route, route, "{kind}");
            let p = ok(&h2(kind, &format!("{rsgdf}\nrange_split = true"), HSE));
            assert!(p.route == route && split_of(&p).is_some(), "{kind}");
        }
        let wb = "[dft]\nfunctional = \"HYB_GGA_XC_WB97X\"";
        for kind in ["ksdft", "uhf", "rohf"] {
            for cell in ["", rsgdf] {
                assert!(ok(&opt(kind, cell, HSE)).optimize, "{kind} {cell}");
            }
            let e = err(&opt(kind, "", wb));
            assert!(
                e.contains("method.task = \"optimize\" with [cell]: ")
                    && e.contains("validated for HSE06 / CAM-B3LYP"),
                "{kind}: {e}"
            );
        }
    }

    /// The k-point UKS and ROKS meta-GGA energies run on either J/K (UKS
    /// #498, ROKS #492).
    #[test]
    fn kmesh_open_shell_meta_gga_runs_on_either_jk() {
        let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nkmesh = [1, 1, 2]";
        for f in [SCAN, TPSS] {
            assert_eq!(ok(&h2("rohf", rsgdf, f)).route, PeriodicRoute::Roks);
            assert_eq!(ok(&h2("uhf", rsgdf, f)).route, PeriodicRoute::Uks);
        }
        assert_eq!(ok(&h2("ksdft", rsgdf, SCAN)).route, PeriodicRoute::Rks);
        assert_eq!(ok(&h2("rohf", rsgdf, HSE)).route, PeriodicRoute::Roks);
        let dense = "kmesh = [1, 1, 2]";
        assert_eq!(ok(&h2("rohf", dense, SCAN)).route, PeriodicRoute::Roks);
    }

    #[test]
    fn optimize_is_accepted_for_every_gamma_scf_route_and_jk() {
        let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
        let pbe = "[dft]\nfunctional = \"PBE\"";
        for (kind, extra, route) in [
            ("rhf", "", PeriodicRoute::Rhf),
            ("uhf", "", PeriodicRoute::Uhf),
            ("rohf", "", PeriodicRoute::Rohf),
            ("ksdft", LDA, PeriodicRoute::Rks),
            ("rhf", pbe, PeriodicRoute::Rks),
            ("uhf", pbe, PeriodicRoute::Uks),
            ("rohf", pbe, PeriodicRoute::Roks),
        ] {
            for jk in ["", rsgdf] {
                let p = ok(&opt(kind, jk, extra));
                assert!(p.optimize, "{kind} {extra} {jk}");
                assert_eq!(p.route, route, "{kind} {extra} {jk}");
                assert!(p.kmesh.is_none());
                assert_eq!(
                    matches!(p.jk, PeriodicJk::RsGdf { .. }),
                    !jk.is_empty(),
                    "{kind} {extra} {jk}"
                );
            }
        }
        // ksdft picks UKS for an open shell (H2 triplet).
        let triplet =
            opt("ksdft", "", LDA).replace("[molecule]\n", "[molecule]\nmultiplicity = 3\n");
        assert_eq!(ok(&triplet).route, PeriodicRoute::Uks);
        // [optimize] is read on the optimize path.
        assert!(ok(&opt("uhf", rsgdf, "[optimize]\nmax_steps = 5")).optimize);
    }

    #[test]
    fn k_point_optimize_resolves_for_hf_and_closed_shell_ks_routes() {
        for (kind, route) in [
            ("rhf", PeriodicRoute::Rhf),
            ("uhf", PeriodicRoute::Uhf),
            ("ksdft", PeriodicRoute::Rks),
        ] {
            let p = ok(&opt(kind, "kmesh = [1, 1, 2]", required(kind)));
            assert!(p.optimize && p.kmesh.is_some(), "{kind}");
            assert_eq!(p.route, route, "{kind}");
        }
        // Global hybrids and GGAs, dense or RS-GDF J/K.
        let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nkmesh = [1, 1, 2]";
        for f in ["PBE", "PBE0", "B3LYP"] {
            let dft = format!("[dft]\nfunctional = \"{f}\"");
            for cell in ["kmesh = [1, 1, 2]", rsgdf] {
                let p = ok(&opt("ksdft", cell, &dft));
                assert!(p.optimize && p.kmesh.is_some(), "{f} {cell}");
                assert_eq!(p.route, PeriodicRoute::Rks, "{f} {cell}");
                assert_eq!(p.functional.as_deref(), Some(f), "{f} {cell}");
            }
        }
    }

    /// `[optimize] scf_warm_start = true` is admitted exactly on the routes
    /// whose periodic optimizer warm-starts (k-point RHF and RKS, fixed lattice
    /// or variable cell) and refused, naming the route, on the others;
    /// `false` is accepted everywhere.
    #[test]
    fn periodic_scf_warm_start_true_only_where_the_route_warm_starts() {
        let k = "kmesh = [1, 1, 2]";
        let pbe = "[dft]\nfunctional = \"PBE\"";
        for warm in ["scf_warm_start = true", "scf_warm_start = false"] {
            for relax in ["", "cell = \"full\"\n"] {
                let o = format!("{relax}{warm}");
                assert_eq!(ok(&vc("rhf", k, "", &o)).route, PeriodicRoute::Rhf);
                assert_eq!(ok(&vc("ksdft", k, pbe, &o)).route, PeriodicRoute::Rks);
            }
        }
        for (kind, cell, extra, route, mesh) in [
            ("rhf", "", "", "RHF", "Gamma point"),
            ("ksdft", "", pbe, "RKS", "Gamma point"),
            ("uhf", k, "", "UHF", "k-point mesh"),
        ] {
            assert!(ok(&vc(kind, cell, extra, "scf_warm_start = false")).optimize);
            let e = err(&vc(kind, cell, extra, "scf_warm_start = true"));
            assert!(
                e.starts_with("[optimize] scf_warm_start = true")
                    && e.contains(&format!("this {route} run ({mesh})")),
                "{kind} {cell}: {e}"
            );
        }
    }

    #[test]
    fn k_point_force_allowlist_is_independent_of_the_energy_gate() {
        // The force entry points (CLI optimize / stress gates, Python
        // with_gradient / with_stress) consult the library
        // `check_deriv_functional`, not the energy resolver, so widening the
        // energy gate cannot silently enable a derivative.
        // The force and the stress share the allowlist.
        use ferric_pbc::kxcgrad::{check_deriv_functional as gate, DerivSpin};
        let common = ["LDA", "PBE", "BLYP", "PBE0", "B3LYP"];
        let spins = [
            DerivSpin::Restricted,
            DerivSpin::Unrestricted,
            DerivSpin::RestrictedOpen,
        ];
        for spin in spins {
            for rsgdf in [false, true] {
                for f in common {
                    gate(spin, rsgdf, f).unwrap_or_else(|e| panic!("{spin:?} {rsgdf} {f}: {e}"));
                }
                for f in ["wB97X-V", "wB97X-L-V", "B2PLYP", "MGGA_X_TPSS"] {
                    assert!(
                        gate(spin, rsgdf, f).is_err(),
                        "{spin:?} {rsgdf} {f} must not pass the derivative allowlist"
                    );
                }
                // Range-separated hybrids: either J/K for every SCF family
                // (#498); every libxc range-separated GGA hybrid at a k-mesh
                // (wB97X, #492); VV10 ones stay refused (above).
                for f in ["HSE06", "HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_WB97X"] {
                    gate(spin, rsgdf, f).unwrap();
                }
            }
        }
        // SCAN / r2SCAN / TPSS: closed shell, UKS and ROKS on either J/K.
        for f in ["SCAN", "r2SCAN", "TPSS"] {
            for spin in spins {
                for rsgdf in [false, true] {
                    gate(spin, rsgdf, f).unwrap_or_else(|e| panic!("{spin:?} {rsgdf} {f}: {e}"));
                }
            }
        }
    }

    #[test]
    fn k_point_optimize_gates() {
        // Pure meta-GGAs now resolve at a mesh with optimize (closed shell).
        for f in ["SCAN", "r2SCAN", "TPSS"] {
            let dft = format!("[dft]\nfunctional = \"{f}\"");
            assert!(ok(&opt("ksdft", "kmesh = [1, 1, 2]", &dft)).optimize, "{f}");
        }
        // Range-separated hybrids: the closed-shell force runs on either J/K.
        let rsgdf = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nkmesh = [1, 1, 2]";
        assert!(ok(&opt("ksdft", "kmesh = [1, 1, 2]", HSE)).optimize);
        assert!(ok(&opt("ksdft", rsgdf, HSE)).optimize);
        // Open-shell KS: the UKS and ROKS SCAN forces run on the dense J/K
        // (#498); the UKS and ROKS RSH forces run on either J/K (#498).
        for kind in ["uhf", "rohf"] {
            assert!(ok(&opt(kind, "kmesh = [1, 1, 2]", SCAN)).optimize, "{kind}");
        }
        for kind in ["uhf", "rohf"] {
            for cell in ["kmesh = [1, 1, 2]", rsgdf] {
                assert!(ok(&opt(kind, cell, HSE)).optimize, "{kind} {cell}");
            }
        }
        // #492: open-shell TPSS and ROKS SCAN on either J/K, and every libxc
        // range-separated GGA hybrid (wB97X) at a mesh.
        let wb = "[dft]\nfunctional = \"HYB_GGA_XC_WB97X\"";
        for kind in ["uhf", "rohf"] {
            for cell in ["kmesh = [1, 1, 2]", rsgdf] {
                for f in [TPSS, SCAN, wb] {
                    assert!(ok(&opt(kind, cell, f)).optimize, "{kind} {cell} {f}");
                }
            }
        }
        for cell in ["kmesh = [1, 1, 2]", rsgdf] {
            assert!(ok(&opt("ksdft", cell, wb)).optimize, "{cell}");
        }
        // UKS, ROKS and ROHF resolve at a mesh with optimize (dense J/K).
        for (kind, dft, route) in [
            ("uhf", "[dft]\nfunctional = \"PBE\"", PeriodicRoute::Uks),
            ("rohf", "[dft]\nfunctional = \"PBE\"", PeriodicRoute::Roks),
            ("rohf", "", PeriodicRoute::Rohf),
        ] {
            let p = ok(&opt(kind, "kmesh = [1, 1, 2]", dft));
            assert!(p.optimize && p.kmesh.is_some(), "{kind} {dft}");
            assert_eq!(p.route, route);
        }
        // ROHF/ROKS and UKS all take RS-GDF forces.
        assert!(ok(&opt("rohf", rsgdf, "")).optimize);
        assert!(ok(&opt("uhf", rsgdf, "[dft]\nfunctional = \"PBE\"")).optimize);
        // A range split with optimize at a mesh goes through the library
        // gate: RHF and UKS pass, the pure meta-GGA is anchored, a hybrid one
        // is refused by name (the split gate: no anchor for a hybrid meta-GGA).
        let rs = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"\nkmesh = [1, 1, 2]\nrange_split = true";
        assert!(ok(&opt("rhf", rs, "")).optimize);
        assert!(ok(&opt("uhf", rs, "[dft]\nfunctional = \"PBE0\"")).optimize);
        assert!(ok(&opt("uhf", rs, "[dft]\nfunctional = \"SCAN\"")).optimize);
        let e = err(&opt("uhf", rs, "[dft]\nfunctional = \"SCAN0\""));
        assert!(
            e.contains("optimize") && e.contains("SCAN0") && e.contains("meta-GGA"),
            "{e}"
        );
    }

    /// `[cell] stress = true` (issue #357): the k-point analytic stress of a
    /// `task = "energy"` run. Accepted on every SCF route with a mesh; every
    /// refusal names the key.
    #[test]
    fn stress_key_gates() {
        let km = "kmesh = [1, 1, 2]\nstress = true";
        let pbe = "[dft]\nfunctional = \"PBE\"";
        for (kind, extra) in [
            ("rhf", ""),
            ("uhf", ""),
            ("rohf", ""),
            ("ksdft", LDA),
            ("rhf", pbe),
            ("uhf", pbe),
            ("rohf", pbe),
        ] {
            assert!(ok(&h2(kind, km, extra)).stress, "{kind} {extra}");
        }
        // Absent / false is the default, with or without a mesh.
        assert!(!ok(&h2("rhf", "kmesh = [1, 1, 2]", "")).stress);
        assert!(!ok(&h2("rhf", "stress = false", "")).stress);
        // Range-separated hybrids: the closed-shell stress runs on either J/K.
        let rs = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";
        assert!(ok(&h2("ksdft", km, HSE)).stress);
        assert!(ok(&h2("ksdft", &format!("{rs}\n{km}"), HSE)).stress);
        // Open-shell SCAN has a dense-AFT stress; the open-shell
        // range-separated stress runs on either J/K (#498); wB97X too since #492.
        assert!(ok(&h2("uhf", km, SCAN)).stress);
        let wb = "[dft]\nfunctional = \"HYB_GGA_XC_WB97X\"";
        for kind in ["uhf", "rohf"] {
            assert!(ok(&h2(kind, km, HSE)).stress, "{kind}");
            assert!(ok(&h2(kind, &format!("{rs}\n{km}"), HSE)).stress, "{kind}");
            // Every libxc range-separated GGA hybrid at a mesh (#492).
            assert!(ok(&h2(kind, km, wb)).stress, "{kind}");
            assert!(ok(&h2(kind, &format!("{rs}\n{km}"), wb)).stress, "{kind}");
        }
        assert!(ok(&h2("ksdft", &format!("{rs}\n{km}"), wb)).stress);
        // Open-shell TPSS and ROKS meta-GGA stress on either J/K (#492).
        for kind in ["uhf", "rohf"] {
            for f in ["SCAN", "r2SCAN", "TPSS"] {
                let dft = format!("[dft]\nfunctional = \"{f}\"");
                assert!(ok(&h2(kind, km, &dft)).stress, "{kind} {f}");
                assert!(
                    ok(&h2(kind, &format!("{rs}\n{km}"), &dft)).stress,
                    "{kind} {f}"
                );
            }
        }
        // The SCAN / r2SCAN stress runs on RS-GDF as on dense J (closed shell).
        for f in ["SCAN", "r2SCAN"] {
            let dft = format!("[dft]\nfunctional = \"{f}\"");
            assert!(ok(&h2("ksdft", &format!("{rs}\n{km}"), &dft)).stress, "{f}");
        }
        // Split RS-GDF (library gate: every route and non-meta-GGA functional at a
        // mesh, any lambda), Gamma point, optimize, correlated routes.
        let split = format!("{rs}\n{km}\nrange_split = true");
        let pbe0 = "[dft]\nfunctional = \"PBE0\"";
        for (kind, extra) in [
            ("rhf", ""),
            ("uhf", ""),
            ("rohf", ""),
            ("rhf", pbe0),
            ("rohf", pbe0),
            ("uhf", pbe0),
            ("rhf", pbe),
            ("uhf", pbe),
            ("rohf", pbe),
        ] {
            assert!(ok(&h2(kind, &split, extra)).stress, "{kind} {extra}");
        }
        // The pure meta-GGA is anchored with a split; a hybrid one has no anchor and
        // the route is named.
        for kind in ["rhf", "uhf"] {
            assert!(ok(&h2(kind, &split, SCAN)).stress, "{kind} SCAN");
        }
        // The closed-shell SCAN0 / TPSSh are anchored with a split since #731; the
        // open-shell hybrid has no derivative at all and the range-separated
        // meta-GGA has no split anchor.
        assert!(ok(&h2("rhf", &split, SCAN0)).stress, "rhf SCAN0");
        let e = err(&h2("uhf", &split, SCAN0));
        assert!(
            e.contains("[cell] stress = true") && e.contains("SCAN0") && e.contains("meta-GGA"),
            "uhf: {e}"
        );
        let e = err(&h2(
            "rhf",
            &split,
            "[dft]\nfunctional = \"HYB_MGGA_XC_LC_TMLYP\"",
        ));
        assert!(
            e.contains("[cell] stress = true")
                && e.contains("HYB_MGGA_XC_LC_TMLYP")
                && e.contains("meta-GGA"),
            "rhf LC-TMLYP: {e}"
        );
        // lambda is not a rule: the derivative is the split energy's at any lambda.
        assert!(ok(&h2("rhf", &format!("{rs}\n{km}\nrange_split = 1.5"), "")).stress);
        // The Gamma point has the stress too, through the library gates the
        // Python `run_*_gamma(with_stress=True)` runs: every route plans, and
        // what the library refuses stays refused by name, naming the key.
        for (kind, extra) in [
            ("rhf", ""),
            ("uhf", ""),
            ("rohf", ""),
            ("ksdft", LDA),
            ("rhf", pbe),
            ("uhf", pbe),
            ("rohf", pbe),
            ("ksdft", HSE),
            ("uhf", HSE),
            // The Gamma ROKS range-separated stress (1x1x1 k-point ROKS stress).
            ("rohf", HSE),
            ("ksdft", SCAN),
            // Gamma open-shell SCAN / r2SCAN stress (routed 1x1x1 UKS / ROKS).
            ("uhf", SCAN),
            ("rohf", SCAN),
            // ... and TPSS (FD-anchored since #492).
            ("uhf", TPSS),
            ("rohf", TPSS),
        ] {
            assert!(
                ok(&h2(kind, "stress = true", extra)).stress,
                "{kind} {extra}"
            );
        }
        for (kind, extra, want) in [
            // Unvalidated range-separated hybrid.
            ("ksdft", wb, "validated for HSE06 / CAM-B3LYP"),
            ("rohf", wb, "validated for HSE06 / CAM-B3LYP"),
        ] {
            let e = err(&h2(kind, "stress = true", extra));
            assert!(
                e.starts_with("[cell] stress = true: ") && e.contains(want),
                "{kind} {extra}: {e}"
            );
        }
        // Another open-shell meta-GGA (a raw component name): the energy gate
        // fires first, at plan time, before the stress key is read.
        for (kind, want) in [
            ("uhf", "unsupported at the Gamma-point UKS"),
            ("rohf", "unsupported at the Gamma-point ROKS"),
        ] {
            let e = err(&h2(kind, "stress = true", RAW_TPSS));
            assert!(e.contains("MGGA_X_TPSS") && e.contains(want), "{kind}: {e}");
        }
        // The ROHF / ROKS stress on RS-GDF J/K is the routed 1x1x1 k-point
        // stress on the SCF's own fit: planned, not refused.
        for (kind, extra) in [("rohf", ""), ("rohf", pbe)] {
            assert!(
                ok(&h2(kind, &format!("{rs}\nstress = true"), extra)).stress,
                "{kind} {extra}"
            );
        }
        // A range-separated ROKS stress is routed on either J/K too.
        assert!(ok(&h2("rohf", &format!("{rs}\nstress = true"), HSE)).stress);
        // A Gamma SCAN / r2SCAN / TPSS stress runs on RS-GDF (the routed RS-GDF
        // J), closed shell and open shell (UKS, and ROKS: its native RS-GDF
        // refusal does not apply to the routed meta-GGA stress); only the
        // LC-TMLYP hybrid, whose open-shell energy is dense-AFT only, is refused.
        for f in [SCAN, TPSS] {
            assert!(ok(&h2("ksdft", &format!("{rs}\nstress = true"), f)).stress);
            for kind in ["uhf", "rohf"] {
                assert!(
                    ok(&h2(kind, &format!("{rs}\nstress = true"), f)).stress,
                    "{kind} {f}"
                );
            }
        }
        for kind in ["uhf", "rohf"] {
            // SCAN0 / TPSSh run on RS-GDF since #731; LC-TMLYP does not.
            assert!(
                ok(&h2(
                    kind,
                    &format!("{rs}\nstress = true"),
                    "[dft]\nfunctional = \"SCAN0\""
                ))
                .stress,
                "{kind} SCAN0"
            );
            let e = err(&h2(
                kind,
                &format!("{rs}\nstress = true"),
                "[dft]\nfunctional = \"HYB_MGGA_XC_LC_TMLYP\"",
            ));
            assert!(
                e.contains("validated on the dense-AFT J/K only"),
                "{kind}: {e}"
            );
        }
        let e = err(&opt("rhf", km, ""));
        assert!(
            e.starts_with(
                "[cell] stress = true is not available with method.task = \"optimize\" at a \
                 fixed lattice"
            ) && e.contains("[optimize] cell = \"full\" or \"isotropic\""),
            "{e}"
        );
        let e = err(&h2(
            "rimp2",
            &format!("{km}\ndenominators = \"shifted\""),
            "",
        ));
        assert_eq!(
            e,
            "[cell] stress = true: periodic MP2 has no analytic stress (rhf, uhf, rohf and \
             ksdft only, at the Gamma point or a k-point mesh)"
        );
    }

    #[test]
    fn optimize_is_refused_for_correlated_routes_and_frequencies() {
        for kind in ["rimp2", "pdep-rpa"] {
            let e = err(&opt(kind, "denominators = \"shifted\"", ""));
            assert!(
                e.contains("optimize") && e.contains("no analytic gradient"),
                "{kind}: {e}"
            );
        }
        let freq = h2("rhf", "", "").replace("kind = ", "task = \"frequencies\"\nkind = ");
        assert!(err(&freq).contains("not implemented for periodic"));
    }

    fn shipped_plan(name: &str) -> PeriodicPlan {
        let root = super::tests::runtime_workspace_root();
        let src = std::fs::read_to_string(root.join("examples").join(name))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        ok(&src)
    }

    #[test]
    fn shipped_periodic_examples_resolve() {
        for name in ["h2-cell-rhf.toml", "h2-cell-kpts-rhf.toml"] {
            assert_eq!(shipped_plan(name).route, PeriodicRoute::Rhf, "{name}");
        }
        let name = "h2-cell-rks-opt.toml";
        let p = shipped_plan(name);
        assert_eq!(p.route, PeriodicRoute::Rks, "{name}");
        assert!(p.optimize && p.kmesh.is_none(), "{name}");
        let name = "h2-cell-kpts-rhf-opt.toml";
        let p = shipped_plan(name);
        assert_eq!(p.route, PeriodicRoute::Rhf, "{name}");
        assert!(p.optimize && p.kmesh.is_some(), "{name}");
    }

    #[test]
    fn shipped_k_point_stress_example_resolves() {
        let name = "h2-cell-kpts-rhf-stress.toml";
        let p = shipped_plan(name);
        assert_eq!(p.route, PeriodicRoute::Rhf, "{name}");
        assert!(p.stress && !p.optimize, "{name}");
        assert_eq!(
            p.kmesh.map(|(_, c)| c),
            Some(ferric_pbc::MeshCentring::MonkhorstPack),
            "{name}"
        );
    }

    #[test]
    fn shipped_k_point_ks_optimize_example_resolves() {
        let name = "h2-cell-kpts-rks-opt.toml";
        let p = shipped_plan(name);
        assert_eq!(p.route, PeriodicRoute::Rks, "{name}");
        assert!(p.optimize && p.kmesh.is_some(), "{name}");
        assert_eq!(p.functional.as_deref(), Some("PBE0"), "{name}");
        let cutoff = p.neighbour_cutoff_bohr.expect("explicit neighbour_cutoff");
        assert!(
            (cutoff - 7.5 * ferric_core::units::ANGSTROM_TO_BOHR).abs() < 1e-12,
            "{name}"
        );
    }

    /// The resolved RS-GDF range-split λ (`None` = off); panics on dense.
    fn split_of(p: &PeriodicPlan) -> Option<f64> {
        match p.jk {
            PeriodicJk::RsGdf { range_split, .. } => range_split,
            PeriodicJk::Dense { .. } => panic!("expected jk = rsgdf"),
        }
    }

    const RSGDF: &str = "jk = \"rsgdf\"\nauxbasis = \"cc-pvdz-ri\"";

    #[test]
    fn range_split_is_accepted_on_every_gamma_rsgdf_energy_route() {
        let pbe = "[dft]\nfunctional = \"PBE\"";
        let den = "denominators = \"shifted\"";
        for (kind, cell, extra) in [
            ("rhf", "", ""),
            ("uhf", "", ""),
            ("rohf", "", ""),
            ("ksdft", "", LDA),
            ("uhf", "", pbe),
            ("rimp2", den, ""),
            ("pdep-rpa", den, ""),
        ] {
            let with = |v: &str| format!("{RSGDF}\n{cell}\nrange_split = {v}");
            let p = ok(&h2(kind, &with("true"), extra));
            assert_eq!(
                split_of(&p),
                Some(ferric_pbc::rsgdf::DEFAULT_RANGE_SPLIT_LAMBDA),
                "{kind} {extra}"
            );
            assert_eq!(split_of(&ok(&h2(kind, &with("0.5"), extra))), Some(0.5));
            // An integer λ is a number too.
            assert_eq!(split_of(&ok(&h2(kind, &with("2"), extra))), Some(2.0));
            assert_eq!(split_of(&ok(&h2(kind, &with("false"), extra))), None);
            // Absent = off.
            assert_eq!(
                split_of(&ok(&h2(kind, &format!("{RSGDF}\n{cell}"), extra))),
                None
            );
        }
    }

    #[test]
    fn range_split_refuses_a_bad_value() {
        for v in ["0", "0.0", "-1.0", "nan", "inf", "\"yes\"", "[1.0]"] {
            let e = err(&h2("rhf", &format!("{RSGDF}\nrange_split = {v}"), ""));
            assert!(
                e.contains("range_split") || e.contains("lambda"),
                "{v}: {e}"
            );
        }
    }

    #[test]
    fn range_split_is_accepted_on_every_kmesh_rsgdf_energy_route() {
        for (kind, extra) in [
            ("rhf", ""),
            ("uhf", ""),
            ("rimp2", "\ndenominators = \"shifted\""),
            ("pdep-rpa", "\ndenominators = \"shifted\""),
        ] {
            let p = ok(&h2(
                kind,
                &format!("{RSGDF}\nkmesh = [1, 1, 2]\nrange_split = 1.0{extra}"),
                "",
            ));
            assert!(p.kmesh.is_some(), "{kind}");
            assert_eq!(split_of(&p), Some(1.0), "{kind}");
            let p = ok(&h2(
                kind,
                &format!("{RSGDF}\nkmesh = [1, 1, 2]\nrange_split = true{extra}"),
                "",
            ));
            assert_eq!(
                split_of(&p),
                Some(ferric_pbc::rsgdf::DEFAULT_RANGE_SPLIT_LAMBDA),
                "{kind}"
            );
        }
    }

    #[test]
    fn range_split_is_refused_where_the_split_is_not_implemented() {
        // Dense J/K: nothing to split (Gamma and kmesh).
        let e = err(&h2("rhf", "range_split = true", ""));
        assert!(e.contains("range_split") && e.contains("rsgdf"), "{e}");
        let e = err(&h2("rhf", "kmesh = [1, 1, 2]\nrange_split = true", ""));
        assert!(e.contains("range_split") && e.contains("rsgdf"), "{e}");
        // The Gamma-point split force is the library's for every SCF route
        // (`check_range_split_deriv`), at any lambda; only a hybrid meta-GGA with a
        // split is refused, naming the route.
        for kind in ["rhf", "uhf", "rohf", "ksdft"] {
            let p = ok(&opt(
                kind,
                &format!("{RSGDF}\nrange_split = true"),
                required(kind),
            ));
            assert!(p.optimize && split_of(&p).is_some(), "{kind}");
        }
        let p = ok(&opt("rhf", &format!("{RSGDF}\nrange_split = 2.0"), ""));
        assert_eq!(split_of(&p), Some(2.0));
        let km_split = format!("{RSGDF}\nkmesh = [1, 1, 2]\nrange_split = true");
        assert!(ok(&opt("ksdft", &km_split, SCAN)).optimize);
        // The closed-shell SCAN0 is anchored with a split (#731); the open-shell
        // hybrid passes its functional gate (#731) and the split gate refuses it,
        // naming the route; the range-separated meta-GGA has no split anchor.
        assert!(ok(&opt("ksdft", &km_split, SCAN0)).optimize);
        let e = err(&opt("uhf", &km_split, SCAN0));
        assert!(
            e.contains(
                "range_split with a force or stress is not supported on the k-point UKS: SCAN0"
            ) && e.contains("a hybrid or other meta-GGA with a split has no anchor"),
            "{e}"
        );
        let e = err(&opt(
            "ksdft",
            &km_split,
            "[dft]\nfunctional = \"HYB_MGGA_XC_LC_TMLYP\"",
        ));
        assert!(
            e.contains("HYB_MGGA_XC_LC_TMLYP") && e.contains("meta-GGA"),
            "{e}"
        );
        // `false` is the construction every route runs: accepted anywhere.
        let p = ok(&h2("rhf", "range_split = false", ""));
        assert!(matches!(p.jk, PeriodicJk::Dense { .. }));
        let p = ok(&opt("rhf", &format!("{RSGDF}\nrange_split = false"), ""));
        assert!(p.optimize && split_of(&p).is_none());
        ok(&h2(
            "rhf",
            &format!("{RSGDF}\nkmesh = [1, 1, 2]\nrange_split = false"),
            "",
        ));
    }

    /// The resolved RS-GDF ω (Bohr⁻¹; `None` = the default); panics on dense.
    fn gdf_omega_of(p: &PeriodicPlan) -> Option<f64> {
        match p.jk {
            PeriodicJk::RsGdf { gdf_omega_bohr, .. } => gdf_omega_bohr,
            PeriodicJk::Dense { .. } => panic!("expected jk = rsgdf"),
        }
    }

    #[test]
    fn gdf_omega_is_parsed_in_the_cell_unit_on_every_rsgdf_route() {
        let den = "denominators = \"shifted\"";
        for (kind, cell) in [
            ("rhf", ""),
            ("uhf", ""),
            ("rohf", ""),
            ("ksdft", ""),
            ("rimp2", den),
            ("pdep-rpa", den),
        ] {
            // h2() writes unit = "bohr": the value is Bohr⁻¹ as given.
            let p = ok(&h2(
                kind,
                &format!("{RSGDF}\n{cell}\ngdf_omega = 0.5"),
                required(kind),
            ));
            assert_eq!(gdf_omega_of(&p), Some(0.5), "{kind}");
            // An integer is a number too.
            let p = ok(&h2(
                kind,
                &format!("{RSGDF}\n{cell}\ngdf_omega = 2"),
                required(kind),
            ));
            assert_eq!(gdf_omega_of(&p), Some(2.0), "{kind}");
            // Absent = the library default (None; today's build bit for bit).
            let p = ok(&h2(kind, &format!("{RSGDF}\n{cell}"), required(kind)));
            assert_eq!(gdf_omega_of(&p), None, "{kind}");
        }
        // k-point energy and Gamma optimize carry it too.
        let p = ok(&h2(
            "rhf",
            &format!("{RSGDF}\nkmesh = [1, 1, 2]\ngdf_omega = 0.5"),
            "",
        ));
        assert!(p.kmesh.is_some());
        assert_eq!(gdf_omega_of(&p), Some(0.5));
        let p = ok(&opt("rhf", &format!("{RSGDF}\ngdf_omega = 0.5"), ""));
        assert!(p.optimize);
        assert_eq!(gdf_omega_of(&p), Some(0.5));
        // unit = "angstrom" (the default): Å⁻¹, converted like [cell] omega.
        let ang =
            h2("rhf", &format!("{RSGDF}\ngdf_omega = 1.0"), "").replace("unit = \"bohr\"\n", "");
        let p = ok(&ang);
        assert!(!p.unit_bohr);
        let want = 1.0 / ANGSTROM_TO_BOHR;
        assert_eq!(gdf_omega_of(&p), Some(want));
        assert!((want - ferric_core::units::BOHR_TO_ANGSTROM).abs() < 1e-12);
    }

    #[test]
    fn gdf_omega_refuses_a_bad_value() {
        for v in ["0", "0.0", "-1.0", "nan", "inf", "-inf"] {
            let e = err(&h2("rhf", &format!("{RSGDF}\ngdf_omega = {v}"), ""));
            assert!(
                e.contains("gdf_omega") && e.contains("finite and > 0"),
                "{v}: {e}"
            );
        }
        // A string is a type error from the typed parse.
        let e = err(&h2("rhf", &format!("{RSGDF}\ngdf_omega = \"1.0\""), ""));
        assert!(e.contains("gdf_omega") || e.contains("invalid type"), "{e}");
    }

    /// `gdf_omega = "auto"` as the plan carries it: `(value, auto)`.
    fn gdf_omega_auto_of(p: &PeriodicPlan) -> (Option<f64>, bool) {
        match p.jk {
            PeriodicJk::RsGdf {
                gdf_omega_bohr,
                gdf_omega_auto,
                ..
            } => (gdf_omega_bohr, gdf_omega_auto),
            PeriodicJk::Dense { .. } => panic!("expected jk = rsgdf"),
        }
    }

    #[test]
    fn gdf_omega_auto_is_opt_in_and_only_on_gamma_energy_runs() {
        // Absent and an explicit number are today's builds: not auto.
        let p = ok(&h2("rhf", RSGDF, ""));
        assert_eq!(gdf_omega_auto_of(&p), (None, false));
        let p = ok(&h2("rhf", &format!("{RSGDF}\ngdf_omega = 1.0"), ""));
        assert_eq!(gdf_omega_auto_of(&p), (Some(1.0), false));
        // "auto" has no value until the run resolves it from the cell.
        for kind in ["rhf", "uhf", "rohf", "ksdft"] {
            let p = ok(&h2(
                kind,
                &format!("{RSGDF}\ngdf_omega = \"auto\""),
                required(kind),
            ));
            assert_eq!(gdf_omega_auto_of(&p), (None, true), "{kind}");
        }
        // Not calibrated for k-points or forces: refused by name.
        let e = err(&h2(
            "rhf",
            &format!("{RSGDF}\nkmesh = [1, 1, 2]\ngdf_omega = \"auto\""),
            "",
        ));
        assert!(e.contains("gdf_omega") && e.contains("Gamma"), "{e}");
        let e = err(&opt("rhf", &format!("{RSGDF}\ngdf_omega = \"auto\""), ""));
        assert!(e.contains("gdf_omega") && e.contains("optimize"), "{e}");
        // The dense J/K has no RS-GDF split.
        let e = err(&h2("rhf", "jk = \"dense\"\ngdf_omega = \"auto\"", ""));
        assert!(e.contains("gdf_omega") && e.contains("dense"), "{e}");
        // Only the exact word, lower case.
        for bad in ["\"Auto\"", "\"automatic\"", "\"\"", "true"] {
            let e = err(&h2("rhf", &format!("{RSGDF}\ngdf_omega = {bad}"), ""));
            assert!(e.contains("gdf_omega") || e.contains("auto"), "{bad}: {e}");
        }
    }

    #[test]
    fn gdf_omega_is_refused_by_the_dense_jk() {
        for cell in [
            "gdf_omega = 1.0",
            "jk = \"dense\"\ngdf_omega = 1.0",
            "kmesh = [1, 1, 2]\ngdf_omega = 1.0",
        ] {
            let e = err(&h2("rhf", cell, ""));
            assert!(
                e.contains("gdf_omega") && e.contains("dense") && e.contains("rsgdf"),
                "{cell}: {e}"
            );
        }
        // Even a bad value names the dense refusal (it is never read there).
        let e = err(&h2("rhf", "gdf_omega = -1.0", ""));
        assert!(e.contains("dense"), "{e}");
        // The hcore split `omega` is a different knob and stays accepted.
        let p = ok(&h2("rhf", "omega = 1.0", ""));
        assert_eq!(p.omega_bohr, Some(1.0));
    }

    #[test]
    fn sr_column_rotation_is_accepted_on_every_gamma_rsgdf_energy_route() {
        let den = "denominators = \"shifted\"";
        let pbe = "[dft]\nfunctional = \"PBE\"";
        for (kind, cell, extra) in [
            ("rhf", "", ""),
            ("uhf", "", ""),
            ("rohf", "", ""),
            ("ksdft", "", LDA),
            ("uhf", "", pbe),
            ("rohf", "", pbe),
            ("rimp2", den, ""),
            ("pdep-rpa", den, ""),
        ] {
            let with = |v: &str| format!("{RSGDF}\n{cell}\nsr_column_rotation = {v}");
            assert!(
                ok(&h2(kind, &with("true"), extra)).sr_column_rotation,
                "{kind}"
            );
            assert!(
                !ok(&h2(kind, &with("false"), extra)).sr_column_rotation,
                "{kind}"
            );
            // Absent = on (the default on a Gamma rsgdf energy run).
            let p = ok(&h2(kind, &format!("{RSGDF}\n{cell}"), extra));
            assert!(p.sr_column_rotation, "{kind}");
            assert_eq!(p.sr_column_rotation_note, "on (default)", "{kind}");
        }
        // It composes with the range split and an explicit gdf_omega.
        let p = ok(&h2(
            "rhf",
            &format!("{RSGDF}\nrange_split = true\ngdf_omega = 0.5\nsr_column_rotation = true"),
            "",
        ));
        assert!(p.sr_column_rotation);
        // A number or a string is a type error from the typed parse.
        for v in ["1", "\"true\""] {
            let e = err(&h2(
                "rhf",
                &format!("{RSGDF}\nsr_column_rotation = {v}"),
                "",
            ));
            assert!(
                e.contains("sr_column_rotation") || e.contains("invalid type"),
                "{v}: {e}"
            );
        }
    }

    #[test]
    fn sr_column_rotation_is_refused_by_name_where_it_cannot_be_honoured() {
        // Dense J/K (the default jk, and written out).
        for cell in [
            "sr_column_rotation = true",
            "jk = \"dense\"\nsr_column_rotation = true",
        ] {
            let e = err(&h2("rhf", cell, ""));
            assert!(
                e.contains("sr_column_rotation") && e.contains("dense") && e.contains("rsgdf"),
                "{cell}: {e}"
            );
        }
        // k-point mesh with the dense J/K: refused like the Gamma dense route.
        let e = err(&h2(
            "rhf",
            "jk = \"dense\"\nkmesh = [1, 1, 2]\nsr_column_rotation = true",
            "",
        ));
        assert!(
            e.contains("sr_column_rotation") && e.contains("dense"),
            "{e}"
        );
        // task = "optimize" accepts it with RS-GDF: the forces differentiate
        // the same rotated walks the energy runs (dense stays refused).
        for kind in ["rhf", "uhf", "rohf", "ksdft"] {
            let p = ok(&opt(
                kind,
                &format!("{RSGDF}\nsr_column_rotation = true"),
                required(kind),
            ));
            assert!(p.optimize && p.sr_column_rotation, "{kind}");
            let e = err(&opt(
                kind,
                "jk = \"dense\"\nsr_column_rotation = true",
                required(kind),
            ));
            assert!(
                e.contains("sr_column_rotation") && e.contains("dense"),
                "{kind}: {e}"
            );
        }
        // false is today's build, which every route runs.
        assert!(!ok(&h2("rhf", "sr_column_rotation = false", "")).sr_column_rotation);
        assert!(
            !ok(&h2(
                "rhf",
                &format!("{RSGDF}\nkmesh = [1, 1, 2]\nsr_column_rotation = false"),
                ""
            ))
            .sr_column_rotation
        );
        let p = ok(&opt(
            "rhf",
            &format!("{RSGDF}\nsr_column_rotation = false"),
            "",
        ));
        assert!(p.optimize && !p.sr_column_rotation);
    }

    #[test]
    fn sr_column_rotation_default_resolves_off_where_unsupported() {
        // Absent: silently off (no refusal) wherever `true` is refused, with
        // the reason in the note; the same TOML with `true` is the refusal.
        let den = "denominators = \"shifted\"";
        // Dense J/K (the default jk, and written out).
        for cell in ["", "jk = \"dense\""] {
            let p = ok(&h2("rhf", cell, ""));
            assert!(!p.sr_column_rotation, "{cell}");
            assert!(
                p.sr_column_rotation_note.starts_with("off (default")
                    && p.sr_column_rotation_note.contains("dense"),
                "{cell}: {}",
                p.sr_column_rotation_note
            );
        }
        // k-point mesh with RS-GDF, on every k-point route: ON (the k-point
        // energy builds implement it); `true` is accepted too.
        for (kind, cell) in [("rhf", ""), ("uhf", ""), ("rimp2", den), ("pdep-rpa", den)] {
            let p = ok(&h2(
                kind,
                &format!("{RSGDF}\n{cell}\nkmesh = [1, 1, 2]"),
                "",
            ));
            assert!(p.sr_column_rotation, "{kind}");
            assert_eq!(p.sr_column_rotation_note, "on (default)", "{kind}");
            let p = ok(&h2(
                kind,
                &format!("{RSGDF}\n{cell}\nkmesh = [1, 1, 2]\nsr_column_rotation = true"),
                "",
            ));
            assert!(p.sr_column_rotation, "{kind}");
        }
        // k-point mesh with the dense J/K: off by default.
        let p = ok(&h2("rhf", "jk = \"dense\"\nkmesh = [1, 1, 2]", ""));
        assert!(!p.sr_column_rotation);
        assert!(p.sr_column_rotation_note.contains("dense"));
        // task = "optimize": ON with RS-GDF (default), off with dense.
        for kind in ["rhf", "uhf", "rohf", "ksdft"] {
            let p = ok(&opt(kind, RSGDF, required(kind)));
            assert!(p.optimize && p.sr_column_rotation, "{kind}");
            assert_eq!(p.sr_column_rotation_note, "on (default)", "{kind}");
            let p = ok(&opt(kind, "", required(kind)));
            assert!(p.optimize && !p.sr_column_rotation, "{kind} dense");
            assert!(
                p.sr_column_rotation_note.starts_with("off (default")
                    && p.sr_column_rotation_note.contains("dense"),
                "{kind}: {}",
                p.sr_column_rotation_note
            );
        }
        // Explicit false is reported as such.
        let p = ok(&h2(
            "rhf",
            &format!("{RSGDF}\nsr_column_rotation = false"),
            "",
        ));
        assert_eq!(
            p.sr_column_rotation_note,
            "off (sr_column_rotation = false)"
        );
        let p = ok(&h2(
            "rhf",
            &format!("{RSGDF}\nsr_column_rotation = true"),
            "",
        ));
        assert_eq!(p.sr_column_rotation_note, "on (sr_column_rotation = true)");
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Water — the stand-in molecule for the config tests that only need
    /// *some* molecule to resolve a `frozen_core` against. Two heavy-atom-free
    /// hydrogens and one oxygen: 5 occupied orbitals, 1 core.
    fn water() -> Molecule {
        Molecule::parse_xyz(
            "3\nwater\nO 0.000000 0.000000 0.117790\n\
             H 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
            0,
            1,
        )
        .unwrap()
    }

    /// The default grids of site/src/reference/input.md: elliptic for the RPA
    /// energies, Gauss-Legendre for GW. A named key is kept on both.
    #[test]
    fn rpa_quadrature_defaults_and_named_keys() {
        use ferric_rpa::config::{QuadratureConfig, QuadratureScheme};
        let unset = RpaCfg::default();
        assert_eq!(
            unset.rpa_quadrature().unwrap(),
            QuadratureConfig::elliptic_default()
        );
        assert_eq!(
            unset.gw_quadrature().unwrap(),
            ferric_gw::default_quadrature()
        );
        let named = |s: &str| RpaCfg {
            quadrature: Some(s.into()),
            ..RpaCfg::default()
        };
        for q in [
            named("minimax").rpa_quadrature().unwrap(),
            named("minimax").gw_quadrature().unwrap(),
        ] {
            assert_eq!(q.scheme, QuadratureScheme::MiniMax);
        }
        assert!(named("elliptic").rpa_quadrature().is_ok());
        let e = named("elliptic").gw_quadrature().unwrap_err();
        assert!(e.contains("[rpa] quadrature"), "{e}");
        assert!(named("gauss").rpa_quadrature().is_err());
    }

    /// The `[rpa]` keys reach the library configuration; unset keeps full rank
    /// and the dense chi0.
    #[test]
    fn pdep_config_is_the_library_default_plus_the_keys() {
        let unset = RpaCfg::default();
        let c = unset
            .pdep_config(unset.rpa_quadrature().unwrap(), 2, Some(7))
            .unwrap();
        assert_eq!((c.frozen_core, c.memory_budget_bytes), (2, Some(7)));
        assert_eq!(c.trunc_thresh, 0.0);
        assert_eq!(c.chi0_sparsity, ferric_rpa::Chi0Sparsity::Dense);
        let set = RpaCfg {
            trunc_thresh: Some(1e-4),
            chi0_sparsity: Some("boys".into()),
            run_diagnostics: true,
            ..RpaCfg::default()
        };
        let c = set
            .pdep_config(set.rpa_quadrature().unwrap(), 0, None)
            .unwrap();
        assert_eq!((c.trunc_thresh, c.run_diagnostics), (1e-4, true));
        assert_ne!(c.chi0_sparsity, ferric_rpa::Chi0Sparsity::Dense);
    }

    // ---- [output]: the JSON run log's config surface ----

    fn parse(toml_src: &str) -> Result<Config, String> {
        toml::from_str::<Config>(toml_src).map_err(|e| e.to_string())
    }

    const MINIMAL: &str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
"#;

    /// THE default: no `[output]` section at all still yields a log path.
    ///
    /// Logging is ON BY DEFAULT and this is the test that says so. If someone
    /// later "fixes" `resolve_json_path` to return `None` when the key is
    /// absent — the shape every other optional knob in this file has — this
    /// fails, which is the point: the asymmetry is deliberate.
    #[test]
    fn omitting_the_output_section_still_logs() {
        let cfg = parse(MINIMAL).expect("minimal config must parse");
        let p = cfg
            .output
            .resolve_json_path(std::path::Path::new("/runs/benzene.toml"));
        assert_eq!(
            p,
            Some(std::path::PathBuf::from("/runs/benzene.ferric.jsonl")),
            "a run with no [output] section must still write a log"
        );
    }

    #[test]
    fn json_false_turns_the_log_off() {
        let cfg = parse(&format!(
            "{MINIMAL}
[output]
json = false
"
        ))
        .unwrap();
        assert_eq!(
            cfg.output
                .resolve_json_path(std::path::Path::new("/runs/x.toml")),
            None
        );
    }

    #[test]
    fn json_true_means_the_default_path() {
        let cfg = parse(&format!(
            "{MINIMAL}
[output]
json = true
"
        ))
        .unwrap();
        assert_eq!(
            cfg.output
                .resolve_json_path(std::path::Path::new("/runs/x.toml")),
            Some(std::path::PathBuf::from("/runs/x.ferric.jsonl"))
        );
    }

    #[test]
    fn json_string_is_used_verbatim() {
        let cfg = parse(&format!(
            "{MINIMAL}
[output]
json = \"logs/custom.jsonl\"
"
        ))
        .unwrap();
        assert_eq!(
            cfg.output
                .resolve_json_path(std::path::Path::new("/runs/x.toml")),
            Some(std::path::PathBuf::from("logs/custom.jsonl"))
        );
    }

    /// `deny_unknown_fields` must still bite inside `[output]` — a typo'd key
    /// is a hard error, never a silent default (the config-honesty convention).
    #[test]
    fn a_typod_output_key_hard_errors() {
        let r = parse(&format!(
            "{MINIMAL}
[output]
jsonn = false
"
        ));
        assert!(
            r.is_err(),
            "typo'd [output] key parsed successfully — deny_unknown_fields regressed"
        );
    }

    /// An `[output] json` value of a type that is neither a string nor a bool
    /// must be an error, not a silent fall-through to the default. The
    /// `untagged` enum makes this the "no variant matched" path.
    #[test]
    fn a_nonsense_json_value_hard_errors() {
        assert!(parse(&format!(
            "{MINIMAL}
[output]
json = 17
"
        ))
        .is_err());
        assert!(parse(&format!(
            "{MINIMAL}
[output]
json = [1, 2]
"
        ))
        .is_err());
    }

    /// Every shipped example must parse. With `deny_unknown_fields` on all
    /// config structs, this doubles as the guard that the strict parser never
    /// rejects a key the examples (and thus users' existing files) rely on.
    ///
    /// Also checks that each example's `[molecule].xyz` path actually resolves
    /// (relative to the workspace root, matching how `ferric` is normally
    /// invoked) — TOML syntax validity alone let `h2_opt.toml` reference a
    /// nonexistent `h2_stretched.xyz` silently for as long as the example
    /// existed (found 2026-07-18 while spot-checking geometry optimization
    /// against literature/PySCF).
    /// Workspace root, resolved at RUN time.
    ///
    /// `env!("CARGO_MANIFEST_DIR")` is baked in at COMPILE time, so under
    /// `cargo nextest archive` -- built in one job, run in another -- it names
    /// a directory that does not exist, and every example "fails to parse" for
    /// want of a file. Walk up from the cwd to the root that actually holds
    /// `examples/` + `testdata/`, falling back to the compile-time path for
    /// plain `cargo test`.
    ///
    /// Extracted rather than inlined because inlining pushed
    /// `all_shipped_examples_parse` from CC 6 to 13 and the complexity gate
    /// caught it -- correctly, since path-walking has nothing to do with what
    /// that test asserts.
    pub(crate) fn runtime_workspace_root() -> std::path::PathBuf {
        let looks_like_root = |p: &std::path::Path| {
            p.join("Cargo.toml").is_file()
                && p.join("examples").is_dir()
                && p.join("testdata").is_dir()
        };
        if let Ok(cwd) = std::env::current_dir() {
            let mut here: Option<&std::path::Path> = Some(cwd.as_path());
            while let Some(p) = here {
                if looks_like_root(p) {
                    return p.to_path_buf();
                }
                here = p.parent();
            }
        }
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// Every basis NAME a shipped example references must resolve through
    /// `ferric_core::basis::bundled`.
    ///
    /// `all_shipped_examples_parse` only checks TOML shape, so an example
    /// naming an unbundled set parses fine and dies at run time with
    /// "unknown bundled basis". Three examples (water-tda, water-tddft-pbe,
    /// water-b2plyp) did exactly that: b2plyp named `cc-pvdz-rifit`, and the two
    /// TDDFT ones fell back to the same unbundled name as the CLI default.
    /// Hence the defaults are checked too (`default_aux_bases_resolve`).
    ///
    /// Static: loads each basis, runs no calculation.
    #[test]
    fn all_shipped_examples_reference_bundled_bases() {
        let workspace_root = runtime_workspace_root();
        let dir = workspace_root.join("examples");
        let mut checked = 0usize;
        let mut failures = Vec::new();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("toml") {
                continue;
            }
            let s = std::fs::read_to_string(&path).unwrap();
            let cfg: Config = toml::from_str(&s)
                .unwrap_or_else(|e| panic!("example {} no longer parses: {e}", path.display()));
            let mut names: Vec<(&str, &str)> = Vec::new();
            if let Some(n) = cfg.basis.name.as_deref() {
                names.push(("[basis] name", n));
            }
            if let Some(p) = cfg.basis.path.as_deref() {
                if !workspace_root.join(p).is_file() {
                    failures.push(format!(
                        "{}: [basis] path = {p:?} does not exist",
                        path.display()
                    ));
                }
            }
            let optional = [
                ("[mp2] auxbasis", cfg.mp2.auxbasis.as_deref()),
                ("[rpa] auxbasis", cfg.rpa.auxbasis.as_deref()),
                ("[scf] df_j_aux", cfg.scf.df_j_aux.as_deref()),
                ("[scf] df_k_aux", cfg.scf.df_k_aux.as_deref()),
                ("[scf] df_guess_aux", cfg.scf.df_guess_aux.as_deref()),
                (
                    "[scf] df_increments_aux",
                    cfg.scf.df_increments_aux.as_deref(),
                ),
            ];
            names.extend(optional.iter().filter_map(|(k, v)| v.map(|v| (*k, v))));
            for rung in &cfg.scf.ladder {
                if let Some(v) = rung.df_j_aux.as_deref() {
                    names.push(("[[scf.ladder]] df_j_aux", v));
                }
                if let Some(v) = rung.df_k_aux.as_deref() {
                    names.push(("[[scf.ladder]] df_k_aux", v));
                }
            }
            for (key, name) in names {
                checked += 1;
                if let Err(e) = ferric_core::basis::bundled(name) {
                    failures.push(format!("{}: {key} = {name:?}: {e}", path.display()));
                }
            }
        }
        assert!(checked > 0, "no basis names found in {}", dir.display());
        assert!(
            failures.is_empty(),
            "shipped examples reference basis sets that are not bundled:\n  {}",
            failures.join("\n  ")
        );
    }

    // --- [qmmm]: the section that made QM/MM reachable from the CLI --------
    //
    // The load-bearing test is `the_mm_field_is_actually_applied`. Every other
    // assertion here also passes if the MM charges are parsed, stored, and
    // then ignored -- a QM/MM run that drops its field still converges and
    // still prints an energy, the VACUUM energy wearing a QM/MM label.

    fn qmmm_fixture(extra: &str) -> String {
        format!(
            "[molecule]\nxyz = \"unused.xyz\"\ncharge = 0\nmultiplicity = 1\n\n\
             [basis]\nname = \"sto-3g\"\n\n[method]\nkind = \"rhf\"\n\n\
             [qmmm]\npqr = \"{}/testdata/molecules/water_na.pqr\"\n{extra}\n",
            runtime_workspace_root().display()
        )
    }

    fn qmmm_cfg(extra: &str) -> QmmmCfg {
        toml::from_str::<Config>(&qmmm_fixture(extra))
            .expect("fixture should parse")
            .qmmm
            .expect("[qmmm] should be present")
    }

    #[test]
    fn qmmm_the_mm_field_is_actually_applied() {
        // Water (QM) + Na+ at 4 A (MM). The CLI energy for this input is
        // -74.9653197421, which matches
        // `ferric.run_rhf(point_charges=[(1.0, 0, 0, 4/0.529...)])` to all 10
        // printed digits; vacuum is -74.9629466809. A run that parsed the
        // charge and dropped it would land on the latter.
        let sys = qmmm_cfg("qm_indices = [0, 1, 2]")
            .to_system(0, 1)
            .expect("system should build");
        assert_eq!(sys.to_qm_molecule().atoms.len(), 3);

        let ext = sys
            .to_external_potential()
            .expect("one MM atom means a non-empty external potential");
        assert_eq!(ext.point_charges.len(), 1);
        let na = &ext.point_charges[0];
        assert!(
            (na.q - 1.0).abs() < 1e-12,
            "the PQR charge column must reach the field, got q = {}",
            na.q
        );
        // 4 Angstrom in Bohr. A unit slip here yields a plausible wrong
        // answer rather than an error, which is why it is asserted.
        let expect_z = 4.0 * ferric_core::units::ANGSTROM_TO_BOHR;
        assert!(
            (na.z - expect_z).abs() < 1e-9,
            "Na z = {} Bohr, expected {expect_z} (4 A)",
            na.z
        );
    }

    #[test]
    fn qmmm_a_radial_selection_picks_the_same_region() {
        // 1.5 A around O catches both H (0.96 A) and not the ion (4 A). The
        // same split reached a different way, so the two selection modes
        // cannot silently disagree.
        let sys = qmmm_cfg("qm_seeds = [0]\nqm_radius_angstrom = 1.5")
            .to_system(0, 1)
            .expect("radial selection should build");
        assert_eq!(sys.to_qm_molecule().atoms.len(), 3);
        assert_eq!(sys.to_external_potential().unwrap().point_charges.len(), 1);
    }

    #[test]
    fn qmmm_two_selections_at_once_are_refused() {
        let err = qmmm_cfg("qm_indices = [0]\nqm_seeds = [0]\nqm_radius_angstrom = 3.0")
            .to_system(0, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not both"), "{err}");
    }

    #[test]
    fn qmmm_no_selection_is_refused() {
        let err = qmmm_cfg("").to_system(0, 1).unwrap_err().to_string();
        assert!(err.contains("no QM region selected"), "{err}");
    }

    #[test]
    fn qmmm_an_unknown_boundary_scheme_is_refused() {
        let err = qmmm_cfg(
            "qm_indices = [0, 1, 2]\nlink_bonds = [[0, 3]]\nboundary_scheme = \"wishful\"",
        )
        .to_system(0, 1)
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown boundary charge scheme"), "{err}");
    }

    #[test]
    fn qmmm_a_scheme_without_link_bonds_is_refused() {
        // It would do nothing, which is worse than an error: it reads as
        // though it did something.
        let err = qmmm_cfg("qm_indices = [0, 1, 2]\nboundary_scheme = \"rc\"")
            .to_system(0, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no link_bonds"), "{err}");
    }

    #[test]
    fn qmmm_an_out_of_range_index_is_refused_rather_than_clamped() {
        let err = qmmm_cfg("qm_indices = [0, 99]")
            .to_system(0, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("out of range"), "{err}");
    }

    #[test]
    fn qmmm_an_unknown_key_is_a_hard_error() {
        // `deny_unknown_fields`, as every other section has: a typo'd knob
        // must not read as a default.
        // `Config` has no Debug, so match rather than unwrap_err.
        let e = match toml::from_str::<Config>(&qmmm_fixture("qm_indices = [0]\nqm_radius = 3.0")) {
            Ok(_) => panic!("an unknown [qmmm] key parsed instead of erroring"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("qm_radius"), "{e}");
    }

    // --- [qmmm] polarizable embedding -----------------------------------

    /// `water_na.pqr` has 4 atoms: three QM water atoms and an MM Na+ (index 3).
    const NA_ALPHA: &str =
        "qm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.0, 0.0, 0.0, 0.5]";

    #[test]
    fn qmmm_polarizabilities_become_bohr3_sites_on_the_mm_atom() {
        let q = qmmm_cfg(NA_ALPHA);
        let sys = q.to_system(0, 1).unwrap();
        let sites = sys.to_polarizable_sites();
        assert_eq!(sites.len(), 1);
        // 0.5 A^3 in Bohr^3, at the ion's position (0, 0, 4 A).
        let b = ferric_core::units::ANGSTROM_TO_BOHR;
        assert_eq!(sites[0].alpha, 0.5 * b * b * b);
        assert_eq!(sites[0].z, 4.0 * b);
        let pol = q.polarizable_embedding(&sys).unwrap().unwrap();
        assert_eq!(pol.sites.len(), 1);
        // The defaults of Python run_qmmm.
        assert_eq!(pol.thole_a, Some(ferric_scf::polarizable::DEFAULT_THOLE_A));
        assert_eq!(pol.dipole_zeta, 1e4);
        assert_eq!(pol.max_sites_dense, 4000);
        assert!(pol.exclusions.is_empty());
    }

    /// The PQR residue field is the molecule: with the ion as the QM region
    /// and the water's oxygen polarizable, the oxygen ignores its own two
    /// hydrogens by default, and `"none"` turns that off.
    #[test]
    fn qmmm_polarization_excludes_the_pqr_residue_by_default() {
        let base = "qm_indices = [3]\npolarizabilities_angstrom3 = [1.44, 0.0, 0.0, 0.0]";
        let pol = |extra: &str| {
            let q = qmmm_cfg(&format!("{base}{extra}"));
            let sys = q.to_system(1, 1).unwrap();
            let h: Vec<[f64; 3]> = [1, 2]
                .iter()
                .map(|&i| [sys.atoms[i].x, sys.atoms[i].y, sys.atoms[i].z_pos])
                .collect();
            (q.polarizable_embedding(&sys).unwrap().unwrap(), h)
        };
        let (p, h) = pol("");
        assert_eq!(p.excluded_charges, vec![h]);
        let (p, _) = pol("\npolarization_exclusions = \"none\"");
        assert!(p.excluded_charges.is_empty() && p.exclusions.is_empty());
        let q = qmmm_cfg(&format!("{base}\npolarization_exclusions = \"bonds\""));
        let e = q
            .polarizable_embedding(&q.to_system(1, 1).unwrap())
            .unwrap_err();
        assert!(e.contains("unknown value"), "{e}");
    }

    #[test]
    fn qmmm_thole_a_selects_the_damping_and_zero_disables_it() {
        let with = |t: &str| {
            let q = qmmm_cfg(&format!("{NA_ALPHA}\nthole_a = {t}"));
            let sys = q.to_system(0, 1).unwrap();
            q.polarizable_embedding(&sys).unwrap().unwrap().thole_a
        };
        assert_eq!(with("1.7"), Some(1.7));
        assert_eq!(with("0.0"), None);
    }

    #[test]
    fn qmmm_without_polarizabilities_is_the_plain_embedding() {
        let q = qmmm_cfg("qm_indices = [0, 1, 2]");
        let sys = q.to_system(0, 1).unwrap();
        assert!(sys.to_polarizable_sites().is_empty());
        assert!(q.polarizable_embedding(&sys).unwrap().is_none());
    }

    #[test]
    fn qmmm_polarizability_lists_are_validated() {
        let err = |extra: &str| {
            qmmm_cfg(extra)
                .to_system(0, 1)
                .map(|_| ())
                .unwrap_err()
                .to_string()
        };
        let e = err("qm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.0, 0.5]");
        assert!(e.contains("2 entries") && e.contains("4 atoms"), "{e}");
        let e = err("qm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.0, 0.0, 0.0, -0.1]");
        assert!(e.contains("polarizabilities_angstrom3[3]"), "{e}");
        let e = err("qm_indices = [0, 1, 2]\nthole_a = 2.0");
        assert!(
            e.contains("thole_a needs polarizabilities_angstrom3"),
            "{e}"
        );
        let e = err(&format!("{NA_ALPHA}\nthole_a = -1.0"));
        assert!(e.contains("thole_a must be finite and >= 0"), "{e}");
        // Nothing polarizable on an MM atom: an error, not a silent no-op.
        let q =
            qmmm_cfg("qm_indices = [0, 1, 2]\npolarizabilities_angstrom3 = [0.5, 0.0, 0.0, 0.0]");
        let sys = q.to_system(0, 1).unwrap();
        let e = q.polarizable_embedding(&sys).unwrap_err();
        assert!(e.contains("nothing would polarize"), "{e}");
    }

    #[test]
    fn qmmm_polarizable_embedding_is_scoped_to_energy_scf_kinds() {
        let cfg = |kind: &str, task: &str, extra: &str| {
            let src = format!(
                "{}\n{extra}",
                qmmm_fixture(NA_ALPHA).replace(
                    "kind = \"rhf\"",
                    &format!("kind = \"{kind}\"\ntask = \"{task}\"")
                )
            );
            toml::from_str::<Config>(&src).unwrap_or_else(|e| panic!("{e}\n{src}"))
        };
        for kind in ["rhf", "uhf", "ksdft"] {
            assert!(
                cfg(kind, "energy", "")
                    .validate_polarizable_embedding()
                    .is_ok(),
                "{kind}"
            );
        }
        for (kind, task, needle) in [
            ("rhf", "optimize", "task = \"energy\" only"),
            ("uhf", "frequencies", "task = \"energy\" only"),
            ("rohf", "energy", "\"rhf\", \"uhf\" and \"ksdft\""),
            ("rimp2", "energy", "\"rhf\", \"uhf\" and \"ksdft\""),
        ] {
            let e = cfg(kind, task, "")
                .validate_polarizable_embedding()
                .expect_err(kind);
            assert!(e.contains(needle), "{kind}/{task}: {e}");
        }
        let e = cfg("rhf", "energy", "[cosmo]\nepsilon = 78.4\n")
            .validate_polarizable_embedding()
            .unwrap_err();
        assert!(e.contains("[cosmo] or [pcm]"), "{e}");
    }

    #[test]
    fn qmmm_pqr_element_symbols_come_from_atom_names() {
        // PDB naming: leading digits stripped, element is the leading alpha
        // run. `CA` resolves to CARBON (alpha carbon), which is the common
        // case in a protein file and is documented as the ambiguity it is.
        assert_eq!(element_from_pqr_name("O"), "O");
        assert_eq!(element_from_pqr_name("HB2"), "H");
        assert_eq!(element_from_pqr_name("1HG1"), "H");
        assert_eq!(element_from_pqr_name("NA"), "Na");
        assert_eq!(element_from_pqr_name("CL"), "Cl");
        assert_eq!(element_from_pqr_name("CA"), "C");
    }

    #[test]
    fn qmmm_an_unresolvable_element_is_refused_in_either_region() {
        // `unwrap_or(0)` used to make this a Z = 0 atom, and what happened
        // then depended on WHERE the atom landed:
        //
        //   QM region -> the basis lookup caught it by luck ("no basis shells
        //                for Z=0"), an error about the wrong thing;
        //   MM region -> NOTHING caught it. MM atoms enter only through charge
        //                and position, so the run completed and printed an
        //                energy with no sign that a record was malformed.
        //
        // The MM case is the one that matters and the one a QM-only test
        // would miss, so both are asserted here.
        let dir = std::env::temp_dir().join("ferric_qmmm_element_test");
        std::fs::create_dir_all(&dir).unwrap();

        let good = "ATOM      1  O   WAT     1       0.000   0.000   0.000 -0.834 1.77\n\
                    ATOM      2  H   WAT     1       0.757   0.586   0.000  0.417 0.00\n\
                    ATOM      3  H   WAT     1      -0.757   0.586   0.000  0.417 0.00\n";
        let bad_mm =
            format!("{good}ATOM      4  XX  ION     2       0.000   0.000   4.000  1.000 1.87\n");
        let bad_qm = "ATOM      1  O   WAT     1       0.000   0.000   0.000 -0.834 1.77\n\
                      ATOM      2  H   WAT     1       0.757   0.586   0.000  0.417 0.00\n\
                      ATOM      3  XX  WAT     1      -0.757   0.586   0.000  0.417 0.00\n\
                      ATOM      4  NA  ION     2       0.000   0.000   4.000  1.000 1.87\n";

        for (name, text, label) in [
            ("bad_mm.pqr", bad_mm.as_str(), "MM region"),
            ("bad_qm.pqr", bad_qm, "QM region"),
        ] {
            let path = dir.join(name);
            std::fs::write(&path, text).unwrap();
            let cfg = QmmmCfg {
                pqr: path.to_str().unwrap().to_string(),
                qm_indices: vec![0, 1, 2],
                qm_seeds: vec![],
                qm_radius_angstrom: None,
                link_bonds: vec![],
                boundary_scheme: default_boundary_scheme(),
                polarizabilities_angstrom3: vec![],
                thole_a: None,
                polarization_exclusions: None,
            };
            match cfg.to_system(0, 1) {
                Ok(_) => panic!("{label}: an unknown element must be refused"),
                Err(e) => {
                    let msg = e.to_string();
                    assert!(
                        msg.contains("not a known element"),
                        "{label}: wrong error: {msg}"
                    );
                    // The INDEX must be there, or the user cannot find the
                    // offending record in a 6000-atom pocket file. Asserting
                    // on the word "atom" alone is not enough -- it also
                    // appears in the prose, so that version of this check
                    // passed against a message with the index removed. The
                    // bad record is index 3 in the MM file and index 2 in the
                    // QM one, so require the specific number.
                    let want = if label == "MM region" {
                        "atom 3"
                    } else {
                        "atom 2"
                    };
                    assert!(msg.contains(want), "{label}: want {want:?} in: {msg}");
                }
            }
        }

        // And a file of resolvable elements must still build.
        let ok = dir.join("ok.pqr");
        std::fs::write(
            &ok,
            format!("{good}ATOM      4  NA  ION     2       0.000   0.000   4.000  1.000 1.87\n"),
        )
        .unwrap();
        let cfg = QmmmCfg {
            pqr: ok.to_str().unwrap().to_string(),
            qm_indices: vec![0, 1, 2],
            qm_seeds: vec![],
            qm_radius_angstrom: None,
            link_bonds: vec![],
            boundary_scheme: default_boundary_scheme(),
            polarizabilities_angstrom3: vec![],
            thole_a: None,
            polarization_exclusions: None,
        };
        assert!(cfg.to_system(0, 1).is_ok(), "a valid PQR must still build");
    }

    #[test]
    fn qmmm_a_short_pqr_record_is_an_error_not_a_skipped_atom() {
        // A silently dropped atom changes the MM field without changing
        // anything a user would look at.
        let dir = std::env::temp_dir().join("ferric_qmmm_pqr_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("short.pqr");
        std::fs::write(&p, "ATOM      1  O   WAT     1       0.0   0.0   0.0\n").unwrap();
        let err = parse_pqr(p.to_str().unwrap()).unwrap_err().to_string();
        assert!(err.contains("expected 10"), "{err}");
    }

    #[test]
    fn all_shipped_examples_parse() {
        // Resolve the workspace at RUN time. `env!("CARGO_MANIFEST_DIR")` is
        // baked in at COMPILE time, so under `cargo nextest archive` -- built
        // in one job, run in another -- it names a directory that does not
        // exist and every example "fails to parse" for want of a file. Walk up
        // from the cwd to the root that actually holds examples/ + testdata/,
        // falling back to the compile-time path for plain `cargo test`. Same
        // fix as the ferric-cli integration tests' `workspace_root()`.
        let workspace_root = runtime_workspace_root();
        let dir = workspace_root.join("examples");
        let mut n = 0;
        for path in super::shipped_examples::tomls_below(&dir) {
            let s = std::fs::read_to_string(&path).unwrap();
            let cfg: Config = match toml::from_str(&s) {
                Ok(c) => c,
                Err(e) => panic!("example {} no longer parses: {e}", path.display()),
            };
            let xyz_path = workspace_root.join(&cfg.molecule.xyz);
            assert!(
                xyz_path.is_file(),
                "example {} references [molecule].xyz = {:?}, which does not exist at {}",
                path.display(),
                cfg.molecule.xyz,
                xyz_path.display()
            );
            n += 1;
        }
        assert!(n > 0, "no example TOMLs found in {}", dir.display());
    }

    // ---- [scf] guess / diis: strict string knobs -------------------------

    fn scf_cfg(scf: &str) -> ScfCfg {
        parse(&format!("{MINIMAL}[scf]\n{scf}"))
            .unwrap_or_else(|e| panic!("[scf] {scf:?} must parse: {e}"))
            .scf
    }

    /// `[scf] eri_precision` is range-checked at load, not first used mid-run.
    #[test]
    fn scf_eri_precision_is_validated_at_load() {
        assert_eq!(scf_cfg("").eri_precision, None);
        let ok = scf_cfg("eri_precision = 1e-16");
        assert_eq!(ok.eri_precision, Some(1e-16));
        assert!(ok.validate().is_ok());
        for bad in ["1e-6", "-1e-20"] {
            let err = scf_cfg(&format!("eri_precision = {bad}"))
                .validate()
                .unwrap_err();
            assert!(err.contains("eri_precision"), "{bad}: {err}");
        }
    }

    /// `[scf] jk_storage` is strict: the four spellings parse, anything else
    /// errors at load and lists them.
    #[test]
    fn scf_ri_k_precision_is_strict() {
        assert_eq!(scf_cfg("").ri_k_precision_resolved().unwrap(), None);
        for v in ["f32", "f64"] {
            let cfg = scf_cfg(&format!("ri_k_precision = \"{v}\""));
            assert_eq!(cfg.ri_k_precision_resolved().unwrap().unwrap().as_str(), v);
        }
        let err = scf_cfg("ri_k_precision = \"single\"")
            .validate()
            .unwrap_err();
        assert!(
            err.contains("ri_k_precision") && err.contains("\"f64\""),
            "{err}"
        );
    }

    /// `[scf] ri_k_local` is off when omitted, takes a tolerance in
    /// (0, 1e-2] Hartree and refuses anything else at load, naming the key.
    #[test]
    fn scf_ri_k_local_takes_a_tolerance_and_refuses_the_rest() {
        assert_eq!(scf_cfg("").ri_k_local_resolved().unwrap(), None);
        let cfg = scf_cfg("ri_k_local = 1e-6");
        assert_eq!(cfg.ri_k_local_resolved().unwrap(), Some(1e-6));
        // Whatever `FERRIC_RI_K_LOCAL` this process inherited.
        let _t = ferric_scf::df_pair::local::override_local_tol_for_test(None);
        let err = scf_cfg("ri_k_local_aux = true").validate().unwrap_err();
        assert!(err.contains("ri_k_local_aux needs a tolerance"), "{err}");
        assert!(scf_cfg("ri_k_local = 1e-6\nri_k_local_aux = true")
            .validate()
            .is_ok());
        for bad in ["0.0", "-1e-6", "0.5"] {
            let err = scf_cfg(&format!("ri_k_local = {bad}"))
                .validate()
                .unwrap_err();
            assert!(err.contains("ri_k_local"), "{bad}: {err}");
        }
    }

    #[test]
    fn scf_jk_storage_is_strict() {
        assert_eq!(scf_cfg("").jk_storage_policy().unwrap(), None);
        for v in ["auto", "memory", "disk", "direct"] {
            let cfg = scf_cfg(&format!("jk_storage = \"{v}\""));
            assert!(cfg.validate().is_ok(), "{v}");
            assert_eq!(cfg.jk_storage_policy().unwrap().unwrap().as_str(), v);
        }
        let err = scf_cfg("jk_storage = \"ram\"").validate().unwrap_err();
        assert!(
            err.contains("jk_storage") && err.contains("\"direct\""),
            "{err}"
        );
    }

    /// `[scf] ri_j_precision` is strict: `"f32"` and `"f64"` parse to the
    /// library values, omitted is `None` (the library default, f64), anything
    /// else errors at load; `"f64"` next to `dfj-f32` in `mixed_kernels` is
    /// refused as a contradiction.
    #[test]
    fn scf_ri_j_precision_is_strict_and_reaches_the_library() {
        use ferric_scf::df_j::RiJPrecision;
        assert_eq!(scf_cfg("").ri_j_precision_resolved().unwrap(), None);
        for (v, want) in [("f32", RiJPrecision::F32), ("f64", RiJPrecision::F64)] {
            let cfg = scf_cfg(&format!("ri_j_precision = \"{v}\""));
            assert!(cfg.validate().is_ok(), "{v}");
            assert_eq!(cfg.ri_j_precision_resolved().unwrap(), Some(want));
        }
        for bad in ["F32", "single", "fp64", ""] {
            let err = scf_cfg(&format!("ri_j_precision = {bad:?}"))
                .validate()
                .unwrap_err();
            assert!(
                err.contains("ri_j_precision") && err.contains("\"f64\""),
                "{bad}: {err}"
            );
        }
        let both = |prec: &str| {
            parse(&format!(
                "{MINIMAL}[precision]\nmode = \"mixed\"\nmixed_kernels = [\"dfj-f32\"]\n\
                 [scf]\nri_j_precision = \"{prec}\"\n"
            ))
            .unwrap()
            .check_ri_j_precision_against_mixed_kernels()
        };
        assert!(both("f32").is_ok());
        let err = both("f64").unwrap_err();
        assert!(err.contains("contradicts"), "{err}");
    }

    /// `[scf] guess` used to accept ANY string: everything but "hcore" silently
    /// ran MINAO, so `guess = "hcroe"` produced a MINAO run the user did not ask
    /// for. Now: the valid spellings resolve, anything else errors and lists them.
    #[test]
    fn scf_guess_is_strict() {
        assert_eq!(scf_cfg("").use_density_guess(), Ok(true), "absent = MINAO");
        assert_eq!(scf_cfg("guess = \"minao\"").use_density_guess(), Ok(true));
        assert_eq!(scf_cfg("guess = \"sad\"").use_density_guess(), Ok(true));
        assert_eq!(scf_cfg("guess = \"hcore\"").use_density_guess(), Ok(false));
        for bad in ["hcroe", "core", "sad-smallbasis", ""] {
            let cfg = scf_cfg(&format!("guess = {bad:?}"));
            let err = cfg.use_density_guess().unwrap_err();
            assert!(err.starts_with("[scf] guess"), "{bad:?}: {err}");
            for valid in ["'minao'", "'sad'", "'hcore'"] {
                assert!(
                    err.contains(valid),
                    "{bad:?}: message must list {valid}: {err}"
                );
            }
            assert!(
                cfg.validate().is_err(),
                "{bad:?}: validate() must reject it too"
            );
        }
    }

    /// `[scf] guess_basis` / `guess_projection` resolve strictly: projection
    /// defaults to "fock", both spellings parse case-insensitively.
    #[test]
    fn scf_guess_basis_resolves() {
        assert_eq!(scf_cfg("").guess_basis_config(), Ok(None));
        let g = scf_cfg("guess_basis = \"6-31g\"")
            .guess_basis_config()
            .unwrap()
            .unwrap();
        assert_eq!(g.projection, ferric_scf::basis2::GuessProjection::Fock);
        let g = scf_cfg("guess_basis = \"sto-3g\"\nguess_projection = \"Overlap\"")
            .guess_basis_config()
            .unwrap()
            .unwrap();
        assert_eq!(g.projection, ferric_scf::basis2::GuessProjection::Overlap);
    }

    /// A NaN `[scf] diis_switch_thresh` is refused: it would compare below no
    /// error and disable the ADIIS/EDIIS commutator veto; +inf stays supported.
    #[test]
    fn scf_diis_switch_thresh_nan_is_refused_and_inf_is_not() {
        let e = scf_cfg("diis = \"ediis\"\ndiis_switch_thresh = nan")
            .validate()
            .unwrap_err();
        assert!(e.contains("diis_switch_thresh") && e.contains("NaN"), "{e}");
        scf_cfg("diis = \"ediis\"\ndiis_switch_thresh = inf")
            .validate()
            .unwrap();
    }

    /// `[scf] mom_reference` parses strictly (case-insensitive, unset is
    /// "previous") and a bad value is a load-time error naming both spellings.
    #[test]
    fn scf_mom_reference_parses_strictly() {
        use ferric_scf::mom::MomReference;
        assert_eq!(
            scf_cfg("").mom_reference_resolved(),
            Ok(MomReference::Previous)
        );
        assert_eq!(
            scf_cfg("mom_reference = \"Initial\"").mom_reference_resolved(),
            Ok(MomReference::Initial)
        );
        let bad = scf_cfg("mom_reference = \"start\"");
        let err = bad.mom_reference_resolved().unwrap_err();
        assert!(err.starts_with("[scf] mom_reference"), "{err}");
        assert!(err.contains("previous") && err.contains("initial"), "{err}");
        assert!(bad.validate().is_err());
    }

    /// A bad `[scf] diis` used to PANIC (a `panic!` in `diis_flavor`), aborting
    /// the process with a backtrace. It must be a clean `Err` naming the valid
    /// values -- checked under `catch_unwind` so a regression to a panic fails
    /// here as a panic-was-caught assertion, not as a crashed test binary.
    #[test]
    fn scf_diis_bad_value_errors_and_does_not_panic() {
        use ferric_scf::diis::DiisFlavor;
        assert_eq!(scf_cfg("").diis_flavor(), Ok(DiisFlavor::Pulay));
        assert_eq!(
            scf_cfg("diis = \"pulay\"").diis_flavor(),
            Ok(DiisFlavor::Pulay)
        );
        assert_eq!(
            scf_cfg("diis = \"adiis\"").diis_flavor(),
            Ok(DiisFlavor::Adiis)
        );
        assert_eq!(
            scf_cfg("diis = \"EDIIS\"").diis_flavor(),
            Ok(DiisFlavor::Ediis)
        );
        let cfg = scf_cfg("diis = \"cdiis\"");
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cfg.diis_flavor()));
        let err = got
            .expect("a bad [scf] diis must return Err, not panic")
            .unwrap_err();
        assert!(err.starts_with("[scf] diis"), "{err}");
        for valid in ["'pulay'", "'adiis'", "'ediis'"] {
            assert!(err.contains(valid), "message must list {valid}: {err}");
        }
        assert!(cfg.validate().is_err());
    }

    /// `load_config` runs the `[scf]` validation, so a typo'd value fails at
    /// load time -- before any integral -- on every entry point (the CLI and
    /// ferric-batch), naming the file.
    #[test]
    fn load_config_rejects_bad_scf_strings() {
        let dir =
            std::env::temp_dir().join(format!("ferric-cli-scf-strict-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cases = [
            ("bad_diis.toml", "[scf]\ndiis = \"cdiis\"\n", "[scf] diis"),
            (
                "bad_guess.toml",
                "[scf]\nguess = \"huckel\"\n",
                "[scf] guess",
            ),
            (
                "bad_rung.toml",
                "[[scf.ladder]]\nguess = \"hcore\"\n[[scf.ladder]]\nguess = \"sad-smallbasis\"\n",
                "rung 1",
            ),
        ];
        for (file, extra, want) in cases {
            let p = dir.join(file);
            std::fs::write(&p, format!("{MINIMAL}{extra}")).unwrap();
            let err = match load_config(p.to_str().unwrap()) {
                Ok(_) => panic!("{file}: load_config accepted a bad value"),
                Err(e) => e,
            };
            assert!(err.contains(want), "{file}: expected {want:?} in: {err}");
        }
        // Positive control: the same file shape with valid values loads.
        let p = dir.join("good.toml");
        std::fs::write(
            &p,
            format!("{MINIMAL}[scf]\ndiis = \"adiis\"\nguess = \"hcore\"\n[[scf.ladder]]\nguess = \"minao\"\n"),
        )
        .unwrap();
        load_config(p.to_str().unwrap()).expect("valid [scf] strings must load");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `[scf] guess_basis` / `guess_projection` fail at load time: unknown
    /// projection or basis, a projection without a basis, and the guess on a
    /// periodic `[cell]` system (whose driver runs before the molecular
    /// validation, so this must be a load-time check).
    #[test]
    fn load_config_rejects_bad_guess_basis_keys() {
        let dir =
            std::env::temp_dir().join(format!("ferric-cli-guess-basis-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cases = [
            (
                "bad_guess_projection.toml",
                "[scf]\nguess_basis = \"6-31g\"\nguess_projection = \"fop\"\n",
                "unknown guess_projection 'fop'",
            ),
            (
                "bad_guess_basis.toml",
                "[scf]\nguess_basis = \"6-31gx\"\n",
                "[scf] guess_basis",
            ),
            (
                "periodic_guess_basis.toml",
                "[scf]\nguess_basis = \"sto-3g\"\n[cell]\nlattice = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]\n",
                "guess_basis is not supported for a periodic",
            ),
            (
                "projection_without_basis.toml",
                "[scf]\nguess_projection = \"overlap\"\n",
                "guess_basis is not",
            ),
        ];
        for (file, extra, want) in cases {
            let p = dir.join(file);
            std::fs::write(&p, format!("{MINIMAL}{extra}")).unwrap();
            let Err(err) = load_config(p.to_str().unwrap()) else {
                panic!("{file}: load_config accepted a bad value");
            };
            assert!(err.contains(want), "{file}: expected {want:?} in: {err}");
        }
        let p = dir.join("good.toml");
        std::fs::write(
            &p,
            format!("{MINIMAL}[scf]\nguess_basis = \"sto-3g\"\nguess_projection = \"overlap\"\n"),
        )
        .unwrap();
        load_config(p.to_str().unwrap()).expect("valid guess_basis keys must load");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `[scf] guess_basis` passes on every molecular run, the correlated
    /// gradients included: they solve their reference on the run's settings.
    #[test]
    fn guess_basis_is_accepted_by_the_optimizers() {
        for kind in ["rhf", "ksdft", "uhf", "rohf", "rimp2", "pdep-rpa"] {
            let c: Config = toml::from_str(&format!(
                "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"{kind}\"\ntask = \"optimize\"\n[scf]\nguess_basis = \"sto-3g\"\n"
            ))
            .expect("test config must parse");
            assert_eq!(c.validate_guess_basis_keys(), Ok(()), "{kind}");
        }
    }

    /// The correlated gradients warn about an explicit `density_conv` looser
    /// than their default, and about nothing else.
    #[test]
    fn a_loose_gradient_density_conv_warns() {
        let warning = |kind: &str, task: &str, scf: &str| {
            let text = format!(
                "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n[scf]\n{scf}"
            );
            let mut c: Config = toml::from_str(&text).expect("test config must parse");
            c.written_keys = written_keys(&text);
            c.loose_gradient_density_conv_warning()
        };
        for kind in methods::kinds(|m| re_solves_reference(m.kind, "optimize")) {
            for task in ["optimize", "frequencies"] {
                // The energy default, written out, is an explicit value here.
                let w = warning(kind, task, "density_conv = 1e-6\n").expect(kind);
                assert!(w.contains("[scf] density_conv"), "{w}");
                for quiet in ["", "density_conv = 1e-9\n", "density_conv = 1e-10\n"] {
                    assert_eq!(warning(kind, task, quiet), None, "{kind} {task} {quiet}");
                }
            }
            assert_eq!(warning(kind, "energy", "density_conv = 1e-5\n"), None);
        }
        assert_eq!(warning("rhf", "optimize", "density_conv = 1e-5\n"), None);
    }

    /// `[scf] jk_digest` passes validation on every geometry run that
    /// reads it, the `pdep-rpa` and RI-MP2-family gradients included (their
    /// gradient routes carry it to the reference they re-solve).
    #[test]
    fn jk_digest_is_accepted_by_the_correlated_gradient_tasks() {
        let cfg = |kind: &str, task: &str| {
            let src = format!(
                "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n[scf]\njk_digest = \"legacy\"\n"
            );
            toml::from_str::<Config>(&src).expect("test config must parse")
        };
        for kind in [
            "pdep-rpa",
            "rimp2",
            "scs-mp2",
            "att-rimp2",
            "scs-mp2-2terfc",
            "rhf",
        ] {
            for task in ["energy", "optimize", "frequencies"] {
                if let Err(e) = cfg(kind, task).validate_loaded_values() {
                    assert!(!e.contains("jk_digest"), "{kind} {task}: {e}");
                }
            }
        }
    }

    // ---- deny_unknown_fields on the nested tables that lacked it ----------

    /// `[external_potential]`, its `[[external_potential.point_charges]]`
    /// entries, and `[[scf.ladder]]` rungs silently IGNORED unknown keys: a
    /// typo'd `feild = [0, 0, 0.01]` ran the unperturbed molecule, and a rung's
    /// `levelshift = 0.5` ran unshifted. Each typo must now fail to parse, and
    /// each correctly-spelled twin must still parse (so the rejection is about
    /// the key, not the table).
    #[test]
    fn nested_tables_reject_unknown_keys() {
        let cases = [
            (
                "[external_potential]\nfield = [0.0, 0.0, 0.01]\n",
                "[external_potential]\nfeild = [0.0, 0.0, 0.01]\n",
                "feild",
            ),
            (
                "[[external_potential.point_charges]]\nq = 1.0\nx = 0.0\ny = 0.0\nz = 5.0\n",
                "[[external_potential.point_charges]]\nq = 1.0\nx = 0.0\ny = 0.0\nz = 5.0\ncharge = 1.0\n",
                "charge",
            ),
            (
                "[[scf.ladder]]\nlevel_shift = 0.5\n",
                "[[scf.ladder]]\nlevelshift = 0.5\n",
                "levelshift",
            ),
        ];
        for (good, typo, key) in cases {
            parse(&format!("{MINIMAL}{good}"))
                .unwrap_or_else(|e| panic!("valid table must parse:\n{good}\n{e}"));
            let err = match parse(&format!("{MINIMAL}{typo}")) {
                Ok(_) => panic!("typo'd key `{key}` was silently accepted:\n{typo}"),
                Err(e) => e,
            };
            assert!(err.contains(key), "error must name `{key}`: {err}");
        }
    }

    /// `[scf] rsh_lr_exchange = "cosx"` in any accepted spelling reads
    /// `cosx_grid`, and refuses the final-grid keys even beside
    /// `k_builder = "cosx"` (which a range-separated functional does not use).
    #[test]
    fn lr_cosx_reads_the_grid_and_refuses_the_final_keys() {
        let parse = |scf: &str| -> Config {
            toml::from_str(&format!(
                "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rks\"\n[scf]\n{scf}"
            ))
            .unwrap()
        };
        let grid = "cosx_grid = { radial = 20, angular = 50 }\n";
        for spelling in ["cosx", "COSX", "Cosx"] {
            let lr = format!("rsh_lr_exchange = \"{spelling}\"\n");
            assert!(
                parse(&format!("{lr}{grid}")).scf.cosx_config(false).is_ok(),
                "{spelling}"
            );
            for kb in ["", "k_builder = \"cosx\"\n"] {
                for key in [
                    "cosx_final_pass = true\n",
                    "cosx_final_grid = { radial = 50, angular = 194 }\n",
                    "cosx_grid_schedule = true\n",
                ] {
                    let e = parse(&format!("{lr}{kb}{key}"))
                        .scf
                        .cosx_config(false)
                        .unwrap_err();
                    assert!(e.contains("rsh_lr_exchange"), "{spelling} {kb} {key}: {e}");
                }
            }
        }
        // Without the long-range route the final pass stays a COSX key.
        let ok = parse("k_builder = \"cosx\"\ncosx_final_pass = true\n");
        assert!(ok.scf.cosx_config(false).is_ok());
    }

    /// `[scf] cosx_fp64_multiplier`: default 0 (router off), `1e5` only when
    /// the router is allowed, explicit values honoured, dead knob refused.
    #[test]
    fn cosx_fp64_multiplier_resolves_and_refuses_dead_knobs() {
        let parse = |scf: &str| -> Config {
            toml::from_str(&format!(
                "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\n{scf}"
            ))
            .unwrap()
        };
        let cosx = "k_builder = \"cosx\"\n";
        // Router not allowed (f64 / cosx-kern not allowed): off, key absent.
        let c = parse(cosx).scf.cosx_config(false).unwrap();
        assert_eq!(c.fp64_multiplier, 0.0);
        assert_eq!(
            parse(cosx).scf.cosx_config(false).unwrap().fp64_multiplier,
            0.0
        );
        // Allowed: the seed default; explicit values (including 0) win.
        let c = parse(cosx).scf.cosx_config(true).unwrap();
        assert_eq!(c.fp64_multiplier, 1e5);
        for (v, want) in [("1e4", 1e4), ("0.0", 0.0), ("1e6", 1e6)] {
            let c = parse(&format!("{cosx}cosx_fp64_multiplier = {v}\n"))
                .scf
                .cosx_config(true)
                .unwrap();
            assert_eq!(c.fp64_multiplier, want, "{v}");
        }
        // Allowed but the screen is off: nothing to route, default stays 0.
        let c = parse(&format!("{cosx}cosx_screen_thresh = 0.0\n"))
            .scf
            .cosx_config(true)
            .unwrap();
        assert_eq!(c.fp64_multiplier, 0.0);
        // Dead knob: any value while not allowed names the three conditions.
        let e = parse(&format!("{cosx}cosx_fp64_multiplier = 1e5\n"))
            .scf
            .cosx_config(false)
            .unwrap_err();
        assert_eq!(e, "[scf] cosx_fp64_multiplier requires k_builder = \"cosx\" and [precision] mode = \"mixed\" with cosx-kern in mixed_kernels");
        let e = parse("k_builder = \"direct\"\ncosx_fp64_multiplier = 1e5\n")
            .scf
            .cosx_config(true)
            .unwrap_err();
        assert!(e.contains("only read with k_builder = \"cosx\""), "{e}");
        // Bad values and a router that cannot act.
        for bad in ["-1.0", "nan", "inf"] {
            let e = parse(&format!("{cosx}cosx_fp64_multiplier = {bad}\n"))
                .scf
                .cosx_config(true)
                .unwrap_err();
            assert!(e.contains("finite value >= 0"), "{bad}: {e}");
        }
        let e = parse(&format!(
            "{cosx}cosx_screen_thresh = 0.0\ncosx_fp64_multiplier = 1e5\n"
        ))
        .scf
        .cosx_config(true)
        .unwrap_err();
        assert!(e.contains("cosx_screen_thresh > 0"), "{e}");
    }

    /// `[scf] cosx_grid_schedule`: off by default, `true` = the library
    /// schedule defaults, a dead knob (hard error) without k_builder = "cosx"
    /// even when `false`, and a strict bool.
    #[test]
    fn cosx_grid_schedule_key_resolves_strictly() {
        let parse = |scf: &str| -> Config {
            toml::from_str(&format!(
                "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\n{scf}"
            ))
            .unwrap()
        };
        // Grid schedule: off by default, on with the library defaults, dead
        // knob without k_builder = "cosx" (also when set to false).
        assert!(parse("k_builder = \"cosx\"\n")
            .scf
            .cosx_config(false)
            .unwrap()
            .schedule
            .is_none());
        assert!(parse("k_builder = \"cosx\"\ncosx_grid_schedule = false\n")
            .scf
            .cosx_config(false)
            .unwrap()
            .schedule
            .is_none());
        let s = parse("k_builder = \"cosx\"\ncosx_grid_schedule = true\n")
            .scf
            .cosx_config(false)
            .unwrap()
            .schedule
            .expect("schedule on");
        assert_eq!(
            (
                s.coarse_grid.n_radial,
                s.coarse_grid.n_angular,
                s.coarse_grid.prune
            ),
            ferric_scf::cosx_schedule::COSX_DEFAULT_COARSE_GRID
        );
        assert_eq!(
            s.switch_dp_max,
            ferric_scf::cosx_schedule::COSX_DEFAULT_SWITCH_DP_MAX
        );
        for kb in ["", "k_builder = \"link\"\n", "k_builder = \"direct\"\n"] {
            for v in ["true", "false"] {
                let e = parse(&format!("{kb}cosx_grid_schedule = {v}\n"))
                    .scf
                    .cosx_config(false)
                    .unwrap_err();
                assert!(e.contains("cosx_grid_schedule"), "{e}");
            }
        }
        assert!(toml::from_str::<Config>(
            "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\nk_builder = \"cosx\"\ncosx_grid_schedule = \"yes\"\n"
        )
        .is_err());
    }

    /// `[scf] cosx_grid` / `cosx_overlap_fit`: parse, resolve, and refuse
    /// when they would be dead knobs (k_builder != "cosx") or name an
    /// untabulated Lebedev order.
    #[test]
    fn cosx_knobs_resolve_strictly() {
        let parse = |scf: &str| -> Config {
            toml::from_str(&format!(
                "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\n{scf}"
            ))
            .unwrap()
        };
        // Defaults: pruned sgx (35,194) plus the sgx (50,434) final pass, fit
        // on, density-driven screen at the library default.
        let c = parse("k_builder = \"cosx\"\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert_eq!((c.grid.n_radial, c.grid.n_angular), (35, 194));
        assert_eq!(c.grid.prune, Some(ferric_dft::prune::PruneScheme::Sgx));
        assert!(c.final_grid.is_some() && !c.final_pass_explicit);
        // cosx_final_pass = false turns the default pass off.
        let c = parse("k_builder = \"cosx\"\ncosx_final_pass = false\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert!(c.final_grid.is_none());
        assert!(c.overlap_fit);
        assert_eq!(
            c.screen_thresh,
            Some(ferric_scf::cosx_k::COSX_DEFAULT_SCREEN_THRESH)
        );
        assert_eq!(
            c.half_transform,
            ferric_scf::cosx_k::CosxHalfTransform::SPARSE_DEFAULT
        );
        // Half transform: both spellings resolve, unknown values and dead knobs error.
        let c = parse("k_builder = \"cosx\"\ncosx_half_transform = \"dense\"\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert_eq!(
            c.half_transform,
            ferric_scf::cosx_k::CosxHalfTransform::Dense
        );
        let c = parse("k_builder = \"cosx\"\ncosx_half_transform = \"sparse\"\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert_eq!(
            c.half_transform,
            ferric_scf::cosx_k::CosxHalfTransform::SPARSE_DEFAULT
        );
        assert!(
            parse("k_builder = \"cosx\"\ncosx_half_transform = \"Dense\"\n")
                .scf
                .cosx_config(false)
                .is_err()
        );
        assert!(
            parse("k_builder = \"link\"\ncosx_half_transform = \"dense\"\n")
                .scf
                .cosx_config(false)
                .is_err()
        );
        // Screen knob: explicit value honoured, 0 disables, negative/NaN refused,
        // dead-knob refused, and > 0 refused with the unscreened cosx-a backend
        // (which resolves to None by itself, never a refusal from the default).
        let c = parse("k_builder = \"cosx\"\ncosx_screen_thresh = 1e-9\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert_eq!(c.screen_thresh, Some(1e-9));
        let c = parse("k_builder = \"cosx\"\ncosx_screen_thresh = 0.0\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert_eq!(c.screen_thresh, Some(0.0));
        assert!(parse("k_builder = \"cosx\"\ncosx_screen_thresh = -1e-7\n")
            .scf
            .cosx_config(false)
            .is_err());
        assert!(parse("k_builder = \"cosx\"\ncosx_screen_thresh = nan\n")
            .scf
            .cosx_config(false)
            .is_err());
        assert!(parse("k_builder = \"link\"\ncosx_screen_thresh = 1e-7\n")
            .scf
            .cosx_config(false)
            .is_err());
        assert!(parse(
            "k_builder = \"cosx\"\ncosx_backend = \"cosx-a\"\ncosx_screen_thresh = 1e-7\n"
        )
        .scf
        .cosx_config(false)
        .is_err());
        let c = parse("k_builder = \"cosx\"\ncosx_backend = \"cosx-a\"\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert!(c.screen_thresh.is_none());
        let c =
            parse("k_builder = \"cosx\"\ncosx_backend = \"cosx-a\"\ncosx_screen_thresh = 0.0\n")
                .scf
                .cosx_config(false)
                .unwrap();
        assert_eq!(c.screen_thresh, Some(0.0));
        // Explicit knobs are honoured.
        let c = parse("k_builder = \"cosx\"\ncosx_grid = { radial = 75, angular = 302 }\ncosx_overlap_fit = false\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert_eq!((c.grid.n_radial, c.grid.n_angular), (75, 302));
        assert!(!c.overlap_fit);
        // Backend: default md3c1e; both spellings resolve; anything else errors.
        use ferric_scf::cosx_k::CosxBackend;
        assert_eq!(c.backend, CosxBackend::Md3c1e);
        let c = parse("k_builder = \"cosx\"\ncosx_backend = \"cosx-a\"\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert_eq!(c.backend, CosxBackend::CosxA);
        let c = parse("k_builder = \"cosx\"\ncosx_backend = \"md3c1e\"\n")
            .scf
            .cosx_config(false)
            .unwrap();
        assert_eq!(c.backend, CosxBackend::Md3c1e);
        assert!(parse("k_builder = \"cosx\"\ncosx_backend = \"libint\"\n")
            .scf
            .cosx_config(false)
            .is_err());
        assert!(parse("k_builder = \"cosx\"\ncosx_backend = \"cosx_a\"\n")
            .scf
            .cosx_config(false)
            .is_err());
        // Dead-knob refusal.
        assert!(parse("cosx_overlap_fit = false\n")
            .scf
            .cosx_config(false)
            .is_err());
        assert!(parse("cosx_backend = \"md3c1e\"\n")
            .scf
            .cosx_config(false)
            .is_err());
        assert!(
            parse("k_builder = \"link\"\ncosx_grid = { radial = 50, angular = 110 }\n")
                .scf
                .cosx_config(false)
                .is_err()
        );
        // Untabulated angular order is a typed error, not a panic.
        assert!(
            parse("k_builder = \"cosx\"\ncosx_grid = { radial = 50, angular = 147 }\n")
                .scf
                .cosx_config(false)
                .is_err()
        );
        // Typo inside the inline table hard-errors at parse time.
        let s = "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rhf\"\n[scf]\nk_builder = \"cosx\"\ncosx_grid = { radial = 50, angulr = 110 }\n";
        assert!(toml::from_str::<Config>(s).is_err());
    }

    /// The kinds and `[mp2]` keys the local approximation used to live
    /// under are GONE, not aliased: each fails as an unknown kind / unknown
    /// key. A silently accepted old key would run the exact method under a
    /// file that asks for a local one (or the reverse).
    #[test]
    fn removed_local_kinds_and_keys_are_rejected() {
        let base = "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"6-31g\"\n\
                    [method]\nkind = \"rimp2\"\n[mp2]\n";
        for key in [
            "lmp2_eps = 1e-4",
            "lmp2_reference = true",
            "drpa_eps = 1e-4",
            "drpa_reference = true",
            "drpa_eps_sweep = [1e-4]",
            "linlccd_eps = 1e-4",
            "direct_aux_radius = 10.0",
            "direct_virt_radius = 12.0",
            "direct_ao_tail = 1e-3",
            "direct_schwarz_skip = 1e-5",
            "direct_batch_merge = 4",
            "direct_gate_cal = 0.7",
            "direct_virt_schwarz_kappa = 1.0",
        ] {
            let name = key.split(' ').next().unwrap();
            let e = toml::from_str::<Config>(&format!("{base}{key}\n"))
                .err()
                .unwrap_or_else(|| panic!("[mp2] {name} must not parse"));
            assert!(e.to_string().contains(name), "{name}: {e}");
        }
        for kind in ["lmp2", "lmp2-direct", "linlccd-amplitude"] {
            assert!(
                !crate::SUPPORTED_METHOD_KINDS.contains(&kind),
                "{kind} must not be a supported kind"
            );
            assert!(
                crate::unsupported_method_message(kind).contains(&format!("\"{kind}\"")),
                "{kind}"
            );
        }
    }

    /// Unknown/typo'd keys must be a parse error, not silently ignored. A
    /// misspelled `trunc_thresh` used to run at the default and report success.
    #[test]
    fn unknown_keys_are_rejected() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "pdep-rpa"
[rpa]
trunc_threshold = 1e-12
"#;
        let err = match toml::from_str::<Config>(toml_str) {
            Ok(_) => panic!("typo'd key parsed successfully — deny_unknown_fields regressed"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("trunc_threshold"),
            "error should name the bad key: {err}"
        );
    }

    /// `[dft] dispersion` parses strictly: the accepted spellings resolve, and
    /// everything else is a hard error rather than a silent no-op.
    ///
    /// The last case is the load-bearing one for this repo's conventions:
    /// there must be NO value that means "compute a zero correction", because
    /// a reported 0.0 dispersion is a physics claim, not an absence.
    #[test]
    fn dispersion_config_parses_strictly() {
        use super::DispersionRequest;

        // "d3bj" takes the running functional's parameters.
        assert_eq!(
            DispersionRequest::parse_config_str("d3bj", Some("PBE")).unwrap(),
            DispersionRequest::D3Bj {
                functional: "PBE".to_string()
            }
        );
        // Case-insensitive, and the "d3(bj)" spelling is accepted too.
        assert!(DispersionRequest::parse_config_str("D3BJ", Some("PBE")).is_ok());
        assert!(DispersionRequest::parse_config_str("d3(bj)", Some("PBE")).is_ok());

        // An explicit functional overrides the running one.
        assert_eq!(
            DispersionRequest::parse_config_str("d3bj(b3lyp)", Some("PBE")).unwrap(),
            DispersionRequest::D3Bj {
                functional: "b3lyp".to_string()
            }
        );

        // "d3bj" with no functional to fall back on must error, not guess.
        assert!(DispersionRequest::parse_config_str("d3bj", None).is_err());
        // An empty parenthesised name is an error, not an empty lookup.
        assert!(DispersionRequest::parse_config_str("d3bj()", Some("PBE")).is_err());
        // MBD@rsSCS: "mbd" takes the running functional, case-insensitively.
        assert_eq!(
            DispersionRequest::parse_config_str("mbd", Some("PBE")).unwrap(),
            DispersionRequest::Mbd {
                functional: "PBE".to_string()
            }
        );
        assert_eq!(
            DispersionRequest::parse_config_str("MBD", Some("pbe0")).unwrap(),
            DispersionRequest::Mbd {
                functional: "pbe0".to_string()
            }
        );
        // An explicit functional overrides the running one.
        assert_eq!(
            DispersionRequest::parse_config_str("MBD(HSE06)", Some("PBE")).unwrap(),
            DispersionRequest::Mbd {
                functional: "hse06".to_string()
            }
        );
        // No functional to fall back on, an empty name, and a functional with
        // no published beta are all errors -- never a default beta.
        assert!(DispersionRequest::parse_config_str("mbd", None).is_err());
        assert!(DispersionRequest::parse_config_str("mbd()", Some("PBE")).is_err());
        let err = DispersionRequest::parse_config_str("mbd", Some("B3LYP"))
            .expect_err("B3LYP has no published MBD@rsSCS beta");
        assert!(err.to_string().contains("B3LYP"), "{err}");
        assert!(DispersionRequest::parse_config_str("mbd(blyp)", Some("PBE")).is_err());

        // Unknown schemes error, and the message lists every accepted spelling.
        let err = DispersionRequest::parse_config_str("d4", Some("PBE")).unwrap_err();
        for spelling in [
            "d3bj",
            "d3(bj)",
            "d3bj(<functional>)",
            "\"mbd\"",
            "mbd(<functional>)",
        ] {
            assert!(
                err.to_string().contains(spelling),
                "{spelling} missing: {err}"
            );
        }
        for bad in [
            "d4",
            "xdm",
            "vv10",
            "yes",
            "true",
            "0",
            "none",
            "off",
            "mbd@rsscs",
            "mbd-nl",
            "ts",
        ] {
            assert!(
                DispersionRequest::parse_config_str(bad, Some("PBE")).is_err(),
                "{bad:?} must be rejected; omitting the key is the only way to \
                 ask for no dispersion"
            );
        }
    }

    /// A `[dft] dispersion` key must actually reach `DftCfg` through the TOML
    /// parser. Without this, the strict parser above could be correct and still
    /// never be called, because `deny_unknown_fields` would reject the key.
    #[test]
    fn dispersion_key_is_accepted_by_the_toml_parser() {
        let body = "[molecule]\nxyz = \"m.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                    [method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"PBE\"\n\
                    dispersion = \"d3bj\"\n";
        let cfg: Config = toml::from_str(body).expect("[dft] dispersion must parse");
        assert_eq!(cfg.dft.dispersion.as_deref(), Some("d3bj"));

        // ... and omitting it leaves it None, which is what "no correction" is.
        let body_off = "[molecule]\nxyz = \"m.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                        [method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"PBE\"\n";
        let cfg_off: Config = toml::from_str(body_off).unwrap();
        assert_eq!(cfg_off.dft.dispersion, None);
    }

    /// `[dft] grid_prune` reaches the strict parser, and unknown values are a
    /// hard error rather than a silent flat grid.
    #[test]
    fn dft_grid_prune_parses_strictly() {
        use ferric_dft::prune::PruneScheme;

        let parse = |body: &str| -> Config {
            toml::from_str(&format!(
                "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"ksdft\"\n[dft]\nfunctional = \"PBE\"\n{body}"
            ))
            .unwrap()
        };

        // Absent → None → the flat default grid.
        assert!(parse("").dft.grid_prune.is_none());

        // Present and valid → the scheme the SCF will use.
        let cfg = parse("grid_prune = \"nwchem\"\n");
        assert_eq!(
            PruneScheme::parse_config_str(cfg.dft.grid_prune.as_deref().unwrap()).unwrap(),
            Some(PruneScheme::NwchemLike)
        );

        // Explicit "none" is accepted and means the flat grid.
        let cfg = parse("grid_prune = \"none\"\n");
        assert_eq!(
            PruneScheme::parse_config_str(cfg.dft.grid_prune.as_deref().unwrap()).unwrap(),
            None
        );

        // Unknown value: the TOML parses (it is a String), but the strict
        // parser the CLI runs it through must REJECT it. A silent default here
        // would be exactly the config-dishonesty this convention forbids.
        let cfg = parse("grid_prune = \"sg1\"\n");
        assert!(
            PruneScheme::parse_config_str(cfg.dft.grid_prune.as_deref().unwrap()).is_err(),
            "an unrecognised grid_prune must be a hard error, not a silent flat grid"
        );
    }

    #[test]
    fn test_parse_config() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
[scf]
max_iter = 50
energy_conv = 1e-9
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.molecule.xyz, "water.xyz");
        assert_eq!(cfg.basis.name.as_deref(), Some("sto-3g"));
        assert_eq!(cfg.method.kind, "rhf");
        assert_eq!(cfg.scf.max_iter, 50);
    }

    #[test]
    fn test_parse_attenuated_config() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "att-rimp2"
[mp2]
auxbasis = "cc-pvdz-ri"
omega = 0.420
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "att-rimp2");
        assert!((cfg.mp2.omega.unwrap() - 0.420).abs() < 1e-10);
    }

    /// `method.kind = "mp2-v"`: the `mp2v_*` keys parse and the builder starts
    /// from the published MP2-V(terfc, aTZ) parameterization.
    #[test]
    fn test_parse_mp2_v_config() {
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "aug-cc-pvtz"
[method]
kind = "mp2-v"
[mp2]
auxbasis = "aug-cc-pvtz-rifit"
frozen_core = 1
mp2v_r0 = 1.00
mp2v_b = 11.0
mp2v_c = 0.0089
mp2v_attenuator = "terfc"
mp2v_vv10_damping = "terfc"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "mp2-v");
        assert_eq!(cfg.mp2.mp2v_r0, Some(1.00));
        assert_eq!(cfg.mp2.mp2v_b, Some(11.0));
        assert_eq!(cfg.mp2.mp2v_c, Some(0.0089));

        let att = cfg.mp2.build_att_vv10_config(&water(), None).unwrap();
        assert!((att.r0_angstrom() - 1.00).abs() < 1e-12);
        // 1.00 A = 1/0.52917721092 Bohr; ~0.529 would mean the conversion inverted.
        assert!(
            (att.r0_bohr - ferric_core::units::ANGSTROM_TO_BOHR).abs() < 1e-12,
            "got {}",
            att.r0_bohr
        );
        assert_eq!(att.vv10.b, 11.0);
        assert_eq!(att.vv10.c, 0.0089);
        assert_eq!(att.frozen_core, 1, "[mp2] frozen_core must thread through");
        assert_eq!(
            att.attenuator,
            ferric_mp2::att_vv10::AttVv10Attenuator::Terfc
        );
        // Eq. 11: the VV10 damping r0 MUST be the same r0 the MP2 half uses.
        match att.vv10_damping {
            ferric_dft::vv10::Vv10Damping::Terfc { r0_bohr, .. } => {
                assert_eq!(r0_bohr, att.r0_bohr)
            }
            other => panic!("MP2-V must damp VV10, got {other:?}"),
        }
    }

    /// An absent `[mp2]` section must give exactly the published parameters —
    /// the CLI default IS `AttVv10Config::mp2_v_terfc_atz()`, not a re-typed
    /// copy of it that could drift from the library.
    #[test]
    fn mp2_v_defaults_are_the_published_parameters() {
        let published = ferric_mp2::att_vv10::AttVv10Config::mp2_v_terfc_atz();
        let att = Mp2Cfg::default()
            .build_att_vv10_config(&water(), None)
            .unwrap();
        assert_eq!(att.r0_bohr, published.r0_bohr);
        assert_eq!(att.vv10.b, published.vv10.b);
        assert_eq!(att.vv10.c, published.vv10.c);
        assert_eq!(att.attenuator, published.attenuator);
        assert_eq!(att.nlc_grid.n_radial, published.nlc_grid.n_radial);
        assert_eq!(att.nlc_grid.n_angular, published.nlc_grid.n_angular);
        assert!(matches!(
            att.vv10_damping,
            ferric_dft::vv10::Vv10Damping::Terfc { .. }
        ));
    }

    /// Setting `mp2v_r0` alone must move the VV10 damping r0 with it. If these
    /// desync, the two halves of Eq. 11 silently use different range
    /// separations — a wrong number that still looks plausible.
    #[test]
    fn mp2_v_r0_override_syncs_the_vv10_damping() {
        let mut mp2 = Mp2Cfg::default();
        mp2.mp2v_r0 = Some(1.05);
        mp2.mp2v_b = Some(12.5); // the Table 1 valley partner for r0 = 1.05
        let att = mp2.build_att_vv10_config(&water(), None).unwrap();
        assert!((att.r0_angstrom() - 1.05).abs() < 1e-12);
        assert_eq!(att.vv10.b, 12.5);
        match att.vv10_damping {
            ferric_dft::vv10::Vv10Damping::Terfc { r0_bohr, .. } => assert_eq!(
                r0_bohr, att.r0_bohr,
                "damping r0 must follow mp2v_r0 (paper Eq. 11)"
            ),
            other => panic!("expected terfc damping, got {other:?}"),
        }
    }

    /// `mp2v_omega` is Å⁻¹ at the TOML boundary and Bohr⁻¹ internally, and it
    /// reaches BOTH halves of Eq. 11: the config's `omega` (MP2 attenuator)
    /// and, via `effective_vv10_damping`, the VV10 damping's seam sharpness.
    #[test]
    fn mp2_v_omega_converts_and_reaches_both_halves() {
        let mp2 = Mp2Cfg {
            mp2v_omega: Some(4.0),
            ..Mp2Cfg::default()
        };
        let att = mp2.build_att_vv10_config(&water(), None).unwrap();
        let expect_bohr_inv = 4.0 * ferric_core::units::BOHR_INV_PER_ANG_INV;
        assert_eq!(att.omega, Some(expect_bohr_inv));
        // ~2.117 Bohr⁻¹; 7.56 would mean the conversion inverted.
        assert!(
            (expect_bohr_inv - 2.116_708_3).abs() < 1e-6,
            "got {expect_bohr_inv}"
        );
        match att.effective_vv10_damping().unwrap() {
            ferric_dft::vv10::Vv10Damping::Terfc {
                r0_bohr,
                omega_bohr_inv,
            } => {
                assert_eq!(r0_bohr, att.r0_bohr);
                assert_eq!(
                    omega_bohr_inv,
                    Some(expect_bohr_inv),
                    "the VV10 damping must carry the SAME omega as the MP2 attenuator"
                );
            }
            other => panic!("expected terfc damping, got {other:?}"),
        }
        // Omitted omega = the linked width, in both halves (byte-identical
        // pre-decoupling behavior).
        let linked = Mp2Cfg::default()
            .build_att_vv10_config(&water(), None)
            .unwrap();
        assert_eq!(linked.omega, None);
        assert!(matches!(
            linked.effective_vv10_damping().unwrap(),
            ferric_dft::vv10::Vv10Damping::Terfc {
                omega_bohr_inv: None,
                ..
            }
        ));
    }

    /// A decoupled omega on the erfc control arm is a hard error, not a silent
    /// no-op (the erfc arm's width is 1/(r0*sqrt(2)) by definition), and
    /// non-positive/non-finite omegas are rejected.
    #[test]
    fn mp2_v_omega_rejects_erfc_and_nonpositive() {
        let mp2 = Mp2Cfg {
            mp2v_omega: Some(2.0),
            mp2v_attenuator: Some("erfc".to_string()),
            ..Mp2Cfg::default()
        };
        let err = mp2.build_att_vv10_config(&water(), None).unwrap_err();
        assert!(err.contains("terfc attenuator only"), "got: {err}");

        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mp2 = Mp2Cfg {
                mp2v_omega: Some(bad),
                ..Mp2Cfg::default()
            };
            let err = mp2.build_att_vv10_config(&water(), None).unwrap_err();
            assert!(err.contains("mp2v_omega"), "omega={bad}: {err}");
        }
    }

    /// The two string knobs parse strictly and the `erfc`/`none` (control)
    /// variants are reachable.
    #[test]
    fn mp2_v_string_knobs_parse_strictly() {
        let mk = |att: Option<&str>, damp: Option<&str>| {
            let mut m = Mp2Cfg::default();
            m.mp2v_attenuator = att.map(|s| s.to_string());
            m.mp2v_vv10_damping = damp.map(|s| s.to_string());
            m.build_att_vv10_config(&water(), None)
        };
        use ferric_mp2::att_vv10::AttVv10Attenuator;
        assert_eq!(
            mk(Some("erfc"), None).unwrap().attenuator,
            AttVv10Attenuator::Erfc
        );
        // Case-insensitive + whitespace-tolerant, like the other string knobs.
        assert_eq!(
            mk(Some("  TERFC "), None).unwrap().attenuator,
            AttVv10Attenuator::Terfc
        );
        assert!(matches!(
            mk(None, Some("none")).unwrap().vv10_damping,
            ferric_dft::vv10::Vv10Damping::None
        ));
        // Unknown values are a hard error, never a silent default.
        let e = mk(Some("terf"), None).unwrap_err();
        assert!(e.contains("terf"), "error should name the bad value: {e}");
        let e = mk(None, Some("vv10")).unwrap_err();
        assert!(e.contains("vv10"), "error should name the bad value: {e}");
    }

    /// A nonpositive/non-finite r0 must be refused at the CLI boundary rather
    /// than propagated into a 1/(r0*sqrt(2)) division.
    #[test]
    fn mp2_v_bad_r0_and_grid_are_rejected() {
        for bad in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
            let mut m = Mp2Cfg::default();
            m.mp2v_r0 = Some(bad);
            assert!(
                m.build_att_vv10_config(&water(), None).is_err(),
                "mp2v_r0 = {bad} must be rejected"
            );
        }
        let mut m = Mp2Cfg::default();
        m.mp2v_nlc_n_radial = Some(0);
        assert!(m.build_att_vv10_config(&water(), None).is_err());
    }

    /// Typo'd `mp2v_*` keys must hard-error (deny_unknown_fields), not silently
    /// run at the published defaults while the user thinks they changed b.
    #[test]
    fn mp2_v_typod_key_is_rejected() {
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "mp2-v"
[mp2]
mp2v_bb = 11.0
"#;
        let err = match toml::from_str::<Config>(toml_str) {
            Ok(_) => panic!("typo'd mp2v key parsed successfully"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("mp2v_bb"),
            "error should name the bad key: {err}"
        );
    }

    #[test]
    fn test_parse_gw_config() {
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "gw"
[rpa]
auxbasis = "cc-pvdz-ri"
n_quad = 16
[gw]
method = "evgw0"
qp_mos = [3, 6]
max_ev_iter = 30
ev_conv_thresh = 1e-5
qp_newton_damp = 0.8
frozen_core = 1
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "gw");
        assert_eq!(cfg.gw.method.as_deref(), Some("evgw0"));
        assert_eq!(cfg.gw.qp_mos, Some([3, 6]));
        assert_eq!(cfg.gw.max_ev_iter, Some(30));
        assert!((cfg.gw.ev_conv_thresh.unwrap() - 1e-5).abs() < 1e-12);
        assert!((cfg.gw.qp_newton_damp.unwrap() - 0.8).abs() < 1e-12);
        assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Count(1)));
        assert_eq!(cfg.gw.parse_method().unwrap(), ferric_gw::GwMethod::EvGw0);
    }

    #[test]
    fn test_parse_gw_config_defaults() {
        // Empty [gw] section (or absent entirely) must parse and default to G0W0.
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "gw"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.gw.parse_method().unwrap(), ferric_gw::GwMethod::G0W0);
    }

    #[test]
    fn test_parse_bse_tda_config() {
        // "bse-tda" reuses [rpa] + [gw] verbatim (no new TOML section) --
        // confirm both sections still parse and thread through with
        // method.kind = "bse-tda".
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "bse-tda"
[rpa]
auxbasis = "cc-pvdz-ri"
n_quad = 16
quadrature = "gauss-legendre"
trunc_thresh = 0.0
eigensolver_conv_thresh = 1e-7
[gw]
frozen_core = 0
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "bse-tda");
        assert_eq!(cfg.rpa.auxbasis.as_deref(), Some("cc-pvdz-ri"));
        assert_eq!(cfg.rpa.n_quad, Some(16));
        assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Count(0)));
    }

    #[test]
    fn test_parse_bse_tda_config_defaults() {
        // Empty [rpa]/[gw] sections (or absent entirely) must still parse.
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "bse-tda"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "bse-tda");
        assert_eq!(cfg.gw.frozen_core, None);
    }

    #[test]
    fn test_parse_tdhf_static_polarizability_config() {
        // "tdhf-static-polarizability" reuses [rpa] + [gw] verbatim (no new
        // TOML section), same pattern as "bse-tda". Requires [rpa].xc (a KS
        // reference) -- confirm both sections + xc + scissor parse and thread
        // through with method.kind = "tdhf-static-polarizability".
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "tdhf-static-polarizability"
[rpa]
auxbasis = "cc-pvdz-ri"
n_quad = 16
quadrature = "gauss-legendre"
trunc_thresh = 0.0
eigensolver_conv_thresh = 1e-7
xc = "PBE"
[gw]
frozen_core = 0
scissor = 0.1
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "tdhf-static-polarizability");
        assert_eq!(cfg.rpa.auxbasis.as_deref(), Some("cc-pvdz-ri"));
        assert_eq!(cfg.rpa.xc.as_deref(), Some("PBE"));
        assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Count(0)));
        assert!((cfg.gw.scissor.unwrap() - 0.1).abs() < 1e-12);
    }

    #[test]
    fn test_parse_tdhf_static_polarizability_config_defaults() {
        // Empty [rpa]/[gw] sections (or absent entirely) must still parse.
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "tdhf-static-polarizability"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "tdhf-static-polarizability");
        assert_eq!(cfg.gw.scissor, None);
    }

    #[test]
    fn gw_method_unknown_string_is_an_error() {
        let mut gw = GwCfg::default();
        gw.method = Some("gw-bse".to_string());
        let err = gw.parse_method().unwrap_err();
        assert!(
            err.contains("gw-bse"),
            "error should name the bad value: {err}"
        );
    }

    #[test]
    fn gw_qp_continuation_is_strict() {
        use ferric_gw::QpContinuation;
        let parse = |toml_gw: &str| {
            let cfg: Config = toml::from_str(&format!(
                "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
                 [method]\nkind = \"gw\"\n[gw]\n{toml_gw}"
            ))
            .unwrap();
            cfg.gw.parse_continuation()
        };
        assert_eq!(
            parse("").unwrap(),
            (
                QpContinuation::Contour,
                ferric_gw::DEFAULT_CONTOUR_MAX_W_EVALS
            )
        );
        assert_eq!(
            parse("qp_continuation = \"Pade\"").unwrap().0,
            QpContinuation::Pade
        );
        assert_eq!(
            parse("qp_continuation = \"contour\"\ncontour_max_w_evals = 50").unwrap(),
            (QpContinuation::Contour, 50)
        );
        assert_eq!(
            parse("qp_continuation = \"hybrid\"").unwrap().0,
            QpContinuation::Hybrid
        );
        let err = parse("qp_continuation = \"cd\"").unwrap_err();
        assert!(err.contains("cd"), "error should name the bad value: {err}");
        assert!(parse("contour_max_w_evals = 0").is_err());
    }

    #[test]
    fn gw_method_is_case_insensitive() {
        let mut gw = GwCfg::default();
        gw.method = Some("EvGW".to_string());
        assert_eq!(gw.parse_method().unwrap(), ferric_gw::GwMethod::EvGw);
    }

    #[test]
    fn test_parse_mp3_config() {
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "mp3"
[mp2]
auxbasis = "cc-pvdz-ri"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "mp3");
        assert_eq!(cfg.mp2.auxbasis.as_deref(), Some("cc-pvdz-ri"));
        assert_eq!(cfg.mp2.frozen_core, FrozenCore::Count(0));
    }

    #[test]
    fn test_parse_rs_mp2_rpa_config() {
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rs-mp2-rpa"
[mp2]
auxbasis = "cc-pvdz-ri"
omega = 0.3
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "rs-mp2-rpa");
        assert_eq!(cfg.mp2.omega, Some(0.3));
        // Default formulation is absent (None → "lr-rings" at runtime).
        assert_eq!(cfg.mp2.formulation, None);
    }

    #[test]
    fn test_parse_rs_mp2_rpa_formulation() {
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rs-mp2-rpa"
[mp2]
auxbasis = "cc-pvdz-ri"
omega = 0.420
formulation = "mixed-rings"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.method.kind, "rs-mp2-rpa");
        assert_eq!(cfg.mp2.formulation.as_deref(), Some("mixed-rings"));
    }

    #[test]
    fn test_parse_rs_mp2_rpa_formulation_lr_rings() {
        let toml_str = r#"
[molecule]
xyz = "testdata/molecules/water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rs-mp2-rpa"
[mp2]
auxbasis = "cc-pvdz-ri"
omega = 0.420
formulation = "lr-rings"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.mp2.formulation.as_deref(), Some("lr-rings"));
    }

    #[test]
    fn parse_chi0_sparsity_variants() {
        use ferric_rpa::config::Chi0Sparsity;
        let mk = |s: Option<&str>| {
            let mut r = RpaCfg::default();
            r.chi0_sparsity = s.map(|x| x.to_string());
            r.parse_chi0_sparsity()
        };
        // None / "dense" → Dense (default, backward compatible).
        assert_eq!(mk(None).unwrap(), Chi0Sparsity::Dense);
        assert_eq!(mk(Some("dense")).unwrap(), Chi0Sparsity::Dense);
        // boys with default (1e-4) + explicit threshold. dist_cutoff defaults to ∞.
        const INF: f64 = f64::INFINITY;
        assert_eq!(
            mk(Some("boys")).unwrap(),
            Chi0Sparsity::BoysScreened {
                thresh: 1e-4,
                dist_cutoff: INF
            }
        );
        assert_eq!(
            mk(Some("boys:1e-3")).unwrap(),
            Chi0Sparsity::BoysScreened {
                thresh: 1e-3,
                dist_cutoff: INF
            }
        );
        // boys with an explicit `@<radius>` distance cutoff (Bohr).
        assert_eq!(
            mk(Some("boys:1e-3@12")).unwrap(),
            Chi0Sparsity::BoysScreened {
                thresh: 1e-3,
                dist_cutoff: 12.0
            }
        );
        // "auto" names no approximation: the dense chi0 at any size.
        for auto in [
            "auto",
            "auto:24",
            "auto:24:5e-4",
            "auto:24:5e-4@8",
            "  AUTO ",
        ] {
            assert_eq!(mk(Some(auto)).unwrap(), Chi0Sparsity::Dense, "{auto}");
        }
        // garbage → error (not silently ignored).
        assert!(mk(Some("frobnicate")).is_err());
        assert!(mk(Some("boys:notanumber")).is_err());
    }

    #[test]
    fn memory_budget_parses() {
        let toml_str = r#"
[molecule]
xyz = "x.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
[memory]
three_index_budget_gb = 6.0
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.memory.three_index_budget_gb, Some(6.0));
    }

    #[test]
    fn memory_budget_gb_parses_and_converts_to_bytes() {
        // The preferred `budget_gb` field: it must parse AND flow through the
        // budget_gb()/budget_bytes() accessors that thread it into every method.
        let toml_str = r#"
[molecule]
xyz = "x.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
[memory]
budget_gb = 16.0
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.memory.budget_gb, Some(16.0));
        assert_eq!(cfg.memory.budget_gb(), Some(16.0));
        assert_eq!(
            cfg.memory.budget_bytes(),
            Some(16 * 1024 * 1024 * 1024),
            "budget_gb must convert to GiB bytes for the resolver"
        );
    }

    #[test]
    fn memory_budget_gb_wins_over_deprecated_alias() {
        // When both are set, the new field wins (documented precedence).
        let toml_str = r#"
[molecule]
xyz = "x.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
[memory]
budget_gb = 20.0
three_index_budget_gb = 6.0
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.memory.budget_gb(), Some(20.0));
    }

    fn memory_toml(memory: &str) -> Config {
        toml::from_str(&format!(
            "[molecule]\nxyz = \"x.xyz\"\n[basis]\nname = \"cc-pvdz\"\n[method]\nkind = \"rhf\"\n[memory]\n{memory}\n"
        ))
        .unwrap()
    }

    #[test]
    fn memory_storage_and_scratch_dir_parse_and_validate() {
        let dir = std::env::temp_dir();
        let cfg = memory_toml(&format!(
            "storage = \"disk\"\nscratch_dir = {:?}",
            dir.to_str().unwrap()
        ));
        assert!(cfg.memory.validate().is_ok());
        for s in ["auto", "memory", "disk", "recompute", "Disk"] {
            let c = memory_toml(&format!("storage = \"{s}\""));
            assert!(c.memory.validate().is_ok(), "{s}");
        }
        assert!(memory_toml("").memory.validate().is_ok());
    }

    #[test]
    fn memory_storage_unknown_value_names_the_allowed_ones() {
        let e = memory_toml("storage = \"tape\"")
            .memory
            .validate()
            .unwrap_err();
        assert!(
            e.contains("tape")
                && e.contains("auto")
                && e.contains("memory")
                && e.contains("disk")
                && e.contains("recompute"),
            "{e}"
        );
    }

    #[test]
    fn memory_scratch_dir_must_exist_and_be_a_directory() {
        let e = memory_toml("scratch_dir = \"/nonexistent/ferric/scratch\"")
            .memory
            .validate()
            .unwrap_err();
        assert!(
            e.contains("scratch_dir") && e.contains("/nonexistent/ferric/scratch"),
            "{e}"
        );
        // A regular file is not a directory.
        let file = std::env::current_exe().unwrap();
        let e = memory_toml(&format!("scratch_dir = {:?}", file.to_str().unwrap()))
            .memory
            .validate()
            .unwrap_err();
        assert!(e.contains("not a directory"), "{e}");
    }

    #[test]
    fn memory_budget_defaults_to_none() {
        let toml_str = r#"
[molecule]
xyz = "x.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.memory.three_index_budget_gb, None);
    }

    #[test]
    fn ladder_rungs_parse_from_toml() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"

[[scf.ladder]]
guess = "sad"
max_iter = 60

[[scf.ladder]]
guess = "hcore"
level_shift = 0.5
max_iter = 80
restart = true
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.scf.ladder.len(), 2);
        assert_eq!(cfg.scf.ladder[0].guess.as_deref(), Some("sad"));
        assert_eq!(cfg.scf.ladder[1].level_shift, Some(0.5));
        assert!(cfg.scf.ladder[1].restart);
        assert!(!cfg.scf.ladder[0].restart);
    }

    /// (d) `[scf] df_guess` parses, defaults to `false`, and an explicit
    /// `true` + `df_guess_aux` round-trips. Unknown keys in `[scf]` must
    /// still hard-error (deny_unknown_fields is unaffected by the new
    /// fields).
    #[test]
    fn scf_df_guess_key_parses_and_defaults_off() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        // df_guess now defaults ON (matches Psi4's DF_SCF_GUESS). The FIELD
        // stays None (user said nothing); the ACCESSOR is what carries the
        // default, so df_increments can still take precedence over it.
        assert_eq!(
            cfg.scf.df_guess, None,
            "absent key must stay None, not be materialised"
        );
        assert!(
            cfg.scf.df_guess_enabled(),
            "df_guess must default to ENABLED"
        );
        assert!(cfg.scf.df_guess_aux.is_none());

        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess = true
df_guess_aux = "def2-universal-jkfit"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(
            cfg.scf.df_guess,
            Some(true),
            "explicit df_guess = true must be recorded as Some(true)"
        );
        assert_eq!(
            cfg.scf.df_guess_aux.as_deref(),
            Some("def2-universal-jkfit")
        );
        assert_eq!(
            cfg.scf.df_guess_aux_resolved().unwrap().as_deref(),
            Some("def2-universal-jkfit")
        );
    }

    /// A typo'd key inside `[scf]` (e.g. `df_gess`) must still hard-error --
    /// adding `df_guess`/`df_guess_aux` must not have loosened
    /// `deny_unknown_fields` on `ScfCfg`.
    #[test]
    fn scf_section_still_rejects_typod_keys_after_df_guess_addition() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_gess = true
"#;
        let err = match toml::from_str::<Config>(toml_str) {
            Ok(_) => {
                panic!("typo'd df_guess key parsed successfully — deny_unknown_fields regressed")
            }
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("df_gess"),
            "error should name the bad key: {err}"
        );
    }

    /// `df_guess_aux` set without `df_guess = true` is a silent-no-op knob
    /// under the project's config-honesty convention -- must be a hard error
    /// from `df_guess_aux_resolved`, not silently ignored.
    #[test]
    fn df_guess_aux_without_df_guess_is_rejected() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess_aux = "def2-universal-jkfit"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        // With df_guess defaulting ON, `df_guess_aux` alone is no longer a
        // silent no-op — it is read. The rejection now applies only when the
        // user EXPLICITLY turned df_guess off while still setting its aux.
        assert!(cfg.scf.df_guess_enabled());
        assert!(
            cfg.scf.df_guess_aux_resolved().is_ok(),
            "df_guess_aux alone is now honoured, since df_guess defaults on"
        );

        let toml_off = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess = false
df_guess_aux = "def2-universal-jkfit"
"#;
        let cfg_off: Config = toml::from_str(toml_off).unwrap();
        assert!(!cfg_off.scf.df_guess_enabled());
        assert!(
            cfg_off.scf.df_guess_aux_resolved().is_err(),
            "df_guess_aux set with an EXPLICIT df_guess=false must be rejected, not silently ignored"
        );
    }

    /// `[scf] df_increments` parses, defaults to `false`, and an explicit
    /// `[scf] check_stability` must parse, default OFF, and round-trip `true`.
    ///
    /// `deny_unknown_fields` means a key that exists in `RhfConfig` but not in
    /// `ScfCfg` is unreachable from TOML while a key present in neither is a
    /// hard error, so a new config field needs BOTH halves and a test that the
    /// halves meet. The default matters as much as the parse: the check costs
    /// a Davidson eigensolve of J/K builds, so defaulting it ON would silently
    /// slow every shipped example.
    #[test]
    fn scf_check_stability_key_parses_and_defaults_off() {
        let base = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
"#;
        let cfg: Config = toml::from_str(base).unwrap();
        assert!(
            !cfg.scf.check_stability,
            "check_stability must default to false -- it costs extra J/K builds"
        );

        let with_key = format!("{base}[scf]\ncheck_stability = true\n");
        let cfg: Config = toml::from_str(&with_key).unwrap();
        assert!(
            cfg.scf.check_stability,
            "[scf] check_stability = true must round-trip"
        );

        // And the key must genuinely reach the solver config, not just parse.
        // (A field that parses into ScfCfg and is never copied into RhfConfig
        // is exactly as useless as one that does not parse.)
        let with_key = format!("{base}[scf]\ncheck_stability = false\n");
        let cfg: Config = toml::from_str(&with_key).unwrap();
        assert!(!cfg.scf.check_stability);
    }

    /// The stability eigensolve's limits: defaults, values, bounds, the
    /// refusal where nothing reads them, and near-miss spellings as unknown
    /// keys.
    #[test]
    fn scf_stability_limit_keys_parse_and_are_scoped() {
        let head = "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                    [method]\nkind = \"uhf\"\n";
        let parse = |scf: &str| toml::from_str::<Config>(&format!("{head}[scf]\n{scf}\n"));
        let limits = |scf: &str| {
            let l = parse(scf).unwrap().scf.stability_limits()?;
            Ok::<_, String>((l.max_iter, l.max_subspace))
        };
        assert_eq!(limits(""), Ok((100, 40)));
        assert_eq!(limits("stability_max_iter = 250"), Ok((250, 40)));
        assert_eq!(limits("stability_max_subspace = 80"), Ok((100, 80)));
        for (bad, says) in [
            (
                "stability_max_iter = 0",
                "[scf] stability_max_iter must be at least 1",
            ),
            (
                "stability_max_subspace = 3",
                "[scf] stability_max_subspace must be at least 4",
            ),
        ] {
            let e = limits(bad).unwrap_err();
            assert!(e.contains(says), "{e}");
            assert!(parse(bad).unwrap().scf.validate().is_err(), "{bad}");
        }
        for on in ["check_stability = true", "stability_descent = true"] {
            let c = parse(&format!("{on}\nstability_max_iter = 250")).unwrap();
            c.validate_cli_wired_keys().unwrap();
        }
        for key in ["stability_max_iter", "stability_max_subspace"] {
            let e = parse(&format!("{key} = 50"))
                .unwrap()
                .validate_cli_wired_keys()
                .unwrap_err();
            assert!(
                e.contains(key) && e.contains("check_stability = true"),
                "{e}"
            );
        }
        for unknown in [
            "stability_max_iters = 9",
            "stability_iter = 9",
            "max_subspace = 9",
        ] {
            let e = parse(unknown).err().unwrap().to_string();
            assert!(e.contains("unknown field"), "{unknown}: {e}");
        }
    }

    /// `true` + `df_increments_aux` round-trips. Mirrors
    /// `scf_df_guess_key_parses_and_defaults_off`.
    #[test]
    fn scf_df_increments_key_parses_and_defaults_off() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert!(
            !cfg.scf.df_increments,
            "df_increments must default to false"
        );
        assert!(cfg.scf.df_increments_aux.is_none());

        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_increments = true
df_increments_aux = "def2-universal-jkfit"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert!(cfg.scf.df_increments);
        assert_eq!(
            cfg.scf.df_increments_aux.as_deref(),
            Some("def2-universal-jkfit")
        );
        assert_eq!(
            cfg.scf.df_increments_aux_resolved().unwrap().as_deref(),
            Some("def2-universal-jkfit")
        );
    }

    /// REGRESSION (caught by CI, not by local runs): once `df_guess` defaults
    /// ON, a user who sets only `df_increments = true` must NOT be rejected by
    /// the df_guess/df_increments mutual-exclusion check. With a plain `bool`
    /// field the defaulted `df_guess` was indistinguishable from an explicit
    /// one, so `df_increments_aux_resolved()` errored and the feature was
    /// unusable without also writing `df_guess = false`.
    #[test]
    fn df_increments_alone_is_not_blocked_by_the_df_guess_default() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_increments = true
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert!(cfg.scf.df_increments);
        assert!(
            !cfg.scf.df_guess_enabled(),
            "df_increments must take precedence over a DEFAULTED df_guess (it runs its own \
             DF pre-stage), otherwise the two are redundant"
        );
        assert_eq!(cfg.scf.df_guess_request(), Some(false));
        assert!(cfg.scf.df_increments_aux_resolved().is_ok());
        assert!(cfg.scf.df_guess_aux_resolved().is_ok());

        // But asking for BOTH explicitly is still a hard error — that is a
        // user requesting two mutually exclusive things, not a default
        // colliding with a request.
        let both = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess = true
df_increments = true
"#;
        let cfg_both: Config = toml::from_str(both).unwrap();
        assert_eq!(cfg_both.scf.df_guess_request(), Some(true));
        assert!(cfg_both.scf.df_increments_aux_resolved().is_err());
        assert!(cfg_both.scf.df_guess_aux_resolved().is_err());
    }

    /// `df_increments_aux` set without `df_increments = true` is a silent
    /// no-op knob otherwise -- rejected by `df_increments_aux_resolved`.
    #[test]
    fn df_increments_aux_without_df_increments_is_rejected() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_increments_aux = "def2-universal-jkfit"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert!(!cfg.scf.df_increments);
        assert!(
            cfg.scf.df_increments_aux_resolved().is_err(),
            "df_increments_aux set with df_increments=false must be rejected, not silently ignored"
        );
    }

    /// `df_guess = true` and `df_increments = true` together must be a hard
    /// error, not a silent "one wins" resolution -- `df_increments` already
    /// runs its own internal DF-guess pre-stage, so composing both would be
    /// ambiguous about which mechanism actually governs the run.
    #[test]
    fn df_guess_and_df_increments_together_is_rejected() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_guess = true
df_increments = true
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert!(cfg.scf.df_guess_aux_resolved().is_err());
        assert!(cfg.scf.df_increments_aux_resolved().is_err());
    }

    /// Adding `df_increments`/`df_increments_aux` must not have loosened
    /// `deny_unknown_fields` on `ScfCfg`.
    #[test]
    fn scf_section_still_rejects_typod_keys_after_df_increments_addition() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rimp2"
[scf]
df_incremnts = true
"#;
        assert!(
            toml::from_str::<Config>(toml_str).is_err(),
            "typo'd df_increments key parsed successfully — deny_unknown_fields regressed"
        );
    }

    #[test]
    fn no_ladder_section_is_empty_and_falls_back_to_default_ladder() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert!(cfg.scf.ladder.is_empty());
        let built = cfg
            .scf
            .build_ladder(&ferric_scf::rhf::RhfConfig::default())
            .unwrap();
        assert_eq!(built.len(), ferric_scf::ladder::default_ladder().len());
    }

    /// Regression: a plain `kind = "ksdft"` run with no `[[scf.ladder]]` table
    /// must escalate via `ksdft_ladder`, NOT `default_ladder_from`. Before this
    /// fix, `build_ladder`'s empty-ladder fallback always called
    /// `default_ladder_from` regardless of whether `base.xc` was set --
    /// `default_ladder_from` hard-codes rung 0's `max_iter` to 60 (ignoring the
    /// caller's own budget) and starves a hybrid/GGA KS-DFT SCF of the
    /// iterations `ksdft_ladder`'s rung 0 gets. Measured effect: benzene/
    /// def2-SVP DF-B3LYP walked the whole 5-rung `default_ladder_from` escalation
    /// to `MaxIter` instead of converging on rung 0 in ~10 iterations the way
    /// `ksdft_ladder` does.
    #[test]
    fn empty_ladder_ksdft_base_dispatches_to_ksdft_ladder() {
        let base = ferric_scf::rhf::RhfConfig::default()
            .with_xc("B3LYP")
            .with_max_iter(100);
        let cfg = ScfCfg::default();
        assert!(cfg.ladder.is_empty());
        let built = cfg.build_ladder(&base).unwrap();
        let expected = ferric_scf::ladder::ksdft_ladder(&base);
        assert_eq!(built.len(), expected.len());
        // ksdft_ladder's rung 0 honors the caller's own max_iter (100 here);
        // default_ladder_from would clamp rung 0 to 60 regardless.
        assert_eq!(built[0].config.max_iter, 100,
            "ksdft rung 0 must honor the caller's own max_iter, not default_ladder_from's hardcoded 60");
        for (i, rung) in built.iter().enumerate() {
            assert_eq!(
                rung.config.xc.as_deref(),
                Some("B3LYP"),
                "rung {i} must carry xc"
            );
        }
    }

    #[test]
    fn empty_ladder_default_escalation_honors_base_scf_block() {
        // Regression for I1: a plain `kind = "rhf"` run with no [[scf.ladder]]
        // table must NOT silently discard the user's [scf] settings by
        // building every rung from RhfConfig::default(). Seed `base` with a
        // mom_after_iter value that differs from RhfConfig's default and
        // assert every rung in the empty-ladder escalation carries it
        // through. max_iter is NOT checked per-rung here: the real ladder
        // (ferric_scf::ladder::default_ladder_from) deliberately escalates
        // max_iter per rung (60/60/60/80/100), so a user's flat [scf]
        // max_iter is a starting point each rung's own budget overrides, not
        // a value every rung inherits unchanged.
        let base = ferric_scf::rhf::RhfConfig::default().with_mom_after_iter(5);
        let cfg = ScfCfg::default();
        assert!(cfg.ladder.is_empty());
        let built = cfg.build_ladder(&base).unwrap();
        assert_eq!(built.len(), ferric_scf::ladder::default_ladder().len());
        for (i, rung) in built.iter().enumerate() {
            assert_eq!(
                rung.config.mom_after_iter, 5,
                "rung {i} must inherit base.mom_after_iter"
            );
            // RI-JK is opt-in: the ladder escalates convergence knobs only and
            // must never silently swap exact 4-index J/K for density fitting
            // (that changes the method, ~1e-4 Ha). The base here leaves the aux
            // unset, so every rung must too.
            assert!(
                rung.config.df_j_aux.is_none(),
                "rung {i} must not inject DF-J aux"
            );
            assert!(
                rung.config.df_k_aux.is_none(),
                "rung {i} must not inject DF-K aux"
            );
        }
        assert_eq!(built[0].config.level_shift, 0.0);
        assert_eq!(
            built[1].config.level_shift, 0.0,
            "rung 1 adds ADIIS, not level shift yet"
        );
        assert!(
            built[2].config.level_shift > 0.0,
            "rung 2 must add level shift"
        );
    }

    #[test]
    fn empty_ladder_default_escalation_does_not_override_user_df_aux() {
        // If the user already set df_j_aux/df_k_aux in [scf], the default
        // escalation must not clobber it with def2-universal-jkfit.
        let base = ferric_scf::rhf::RhfConfig::default()
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap())
            .with_df_k_aux(ferric_scf::options::AuxBasis::parse("cc-pvtz-jkfit").unwrap());
        let cfg = ScfCfg::default();
        let built = cfg.build_ladder(&base).unwrap();
        for rung in &built {
            assert_eq!(
                rung.config
                    .df_j_aux
                    .as_ref()
                    .map(ferric_scf::options::AuxBasis::label),
                Some("cc-pvtz-jkfit")
            );
            assert_eq!(
                rung.config
                    .df_k_aux
                    .as_ref()
                    .map(ferric_scf::options::AuxBasis::label),
                Some("cc-pvtz-jkfit")
            );
        }
    }

    #[test]
    fn external_potential_section_parses() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
task = "energy"

[[external_potential.point_charges]]
q = 1.0
x = 0.0
y = 0.0
z = 5.0

[external_potential]
field = [0.0, 0.0, 0.001]
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(cfg.external_potential.point_charges.len(), 1);
        assert_eq!(cfg.external_potential.point_charges[0].q, 1.0);
        assert_eq!(cfg.external_potential.field, Some([0.0, 0.0, 0.001]));
    }

    #[test]
    fn external_potential_section_optional() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
task = "energy"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert!(cfg.external_potential.point_charges.is_empty());
        assert!(cfg.external_potential.field.is_none());
    }

    #[test]
    fn cosmo_section_parses() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "cc-pvdz"
[method]
kind = "rhf"
task = "energy"

[cosmo]
epsilon = 78.39
radius_scale = 1.17
lebedev_order = 110
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        let cosmo = cfg.cosmo.expect("cosmo section should parse to Some");
        assert_eq!(cosmo.epsilon, 78.39);
        assert_eq!(cosmo.radius_scale, 1.17);
        assert_eq!(cosmo.lebedev_order, 110);
    }

    #[test]
    fn cosmo_section_defaults_when_partially_specified() {
        // radius_scale/lebedev_order have serde defaults; only epsilon is
        // effectively required (no #[serde(default)] on it — an omitted
        // epsilon is a real user error, not a silently-defaulted value).
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"

[cosmo]
epsilon = 78.39
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        let cosmo = cfg.cosmo.unwrap();
        assert_eq!(cosmo.epsilon, 78.39);
        assert_eq!(cosmo.radius_scale, ferric_scf::cosmo::DEFAULT_RADIUS_SCALE);
        assert_eq!(
            cosmo.lebedev_order,
            ferric_scf::cosmo::DEFAULT_LEBEDEV_ORDER
        );
    }

    #[test]
    fn cosmo_section_optional_defaults_to_none() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"
task = "energy"
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        assert!(cfg.cosmo.is_none());
    }

    #[test]
    fn cosmo_section_rejects_typo_key() {
        // deny_unknown_fields on CosmoConfig: a typo'd key must hard-error,
        // never silently no-op (config-honesty convention).
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"

[cosmo]
epsilonn = 78.39
"#;
        let result: Result<Config, _> = toml::from_str(toml_str);
        assert!(
            result.is_err(),
            "typo'd cosmo key should fail to parse, not silently default"
        );
    }

    #[test]
    fn configured_ladder_rung_overrides_base_fields() {
        let toml_str = r#"
[molecule]
xyz = "water.xyz"
[basis]
name = "sto-3g"
[method]
kind = "rhf"

[[scf.ladder]]
guess = "hcore"
level_shift = 0.3
max_iter = 42
"#;
        let cfg: Config = toml::from_str(toml_str).unwrap();
        let base = ferric_scf::rhf::RhfConfig::default();
        let built = cfg.scf.build_ladder(&base).unwrap();
        assert_eq!(built.len(), 1);
        assert_eq!(built[0].config.level_shift, 0.3);
        assert_eq!(built[0].config.max_iter, 42);
        assert!(!built[0].config.use_sad_guess);
        assert!(!built[0].restart);
    }

    // ---- frozen_core: the `"auto"` surface -------------------------------

    /// Minimal TOML with `body` appended, for the frozen-core cases.
    fn cfg_with(body: &str) -> Result<Config, toml::de::Error> {
        toml::from_str(&format!(
            "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"cc-pvdz\"\n\
             [method]\nkind = \"rimp2\"\n{body}"
        ))
    }

    #[test]
    fn frozen_core_accepts_auto_in_every_correlation_section() {
        let cfg = cfg_with("[mp2]\nfrozen_core = \"auto\"\n[rpa]\nfrozen_core = \"auto\"\n[gw]\nfrozen_core = \"auto\"\n")
            .unwrap();
        assert_eq!(cfg.mp2.frozen_core, FrozenCore::Auto);
        assert_eq!(cfg.rpa.frozen_core, FrozenCore::Auto);
        assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Auto));
    }

    #[test]
    fn frozen_core_still_accepts_a_plain_integer() {
        // The pre-existing surface: every input file in the wild writes a
        // number, and every one of them must keep parsing to that number.
        let cfg =
            cfg_with("[mp2]\nfrozen_core = 3\n[rpa]\nfrozen_core = 0\n[gw]\nfrozen_core = 5\n")
                .unwrap();
        assert_eq!(cfg.mp2.frozen_core, FrozenCore::Count(3));
        assert_eq!(cfg.rpa.frozen_core, FrozenCore::Count(0));
        assert_eq!(cfg.gw.frozen_core, Some(FrozenCore::Count(5)));
        assert_eq!(cfg.mp2.frozen_core.resolve(&water()), 3);
    }

    #[test]
    fn frozen_core_defaults_to_all_electron() {
        // Frozen core is OPT-IN. Flipping this default would silently change
        // every published ferric correlation energy, so it is a test, not a
        // comment.
        let cfg = cfg_with("").unwrap();
        assert_eq!(cfg.mp2.frozen_core, FrozenCore::Count(0));
        assert_eq!(cfg.rpa.frozen_core, FrozenCore::Count(0));
        assert_eq!(cfg.gw.frozen_core, None);
        assert_eq!(cfg.mp2.frozen_core.resolve(&water()), 0);
        assert!(!cfg.mp2.frozen_core.is_auto());
    }

    #[test]
    fn frozen_core_accepts_the_documented_spellings() {
        for (body, want) in [
            ("frozen_core = \"auto\"", FrozenCore::Auto),
            ("frozen_core = \"AUTO\"", FrozenCore::Auto), // case-insensitive
            ("frozen_core = \"  auto \"", FrozenCore::Auto), // trimmed
            ("frozen_core = true", FrozenCore::Auto),     // freeze_core = true elsewhere
            ("frozen_core = \"none\"", FrozenCore::Count(0)),
            ("frozen_core = false", FrozenCore::Count(0)),
        ] {
            let cfg = cfg_with(&format!("[mp2]\n{body}\n")).unwrap();
            assert_eq!(cfg.mp2.frozen_core, want, "[mp2] {body}");
        }
    }

    /// The error text from a body the parser must REJECT.
    ///
    /// Spelled out rather than `unwrap_err()` because `Config` has no `Debug`
    /// impl (and does not need one for its own sake).
    fn cfg_err(body: &str) -> String {
        match cfg_with(body) {
            Ok(_) => panic!("expected the parser to reject: {body:?}"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn frozen_core_rejects_an_unknown_spelling() {
        // The whole point of a strict parse: `"fc"` that silently meant 0
        // would correlate the core and change the energy with no diagnostic.
        let err = cfg_err("[mp2]\nfrozen_core = \"fc\"\n");
        assert!(err.contains("unknown value"), "{err}");
        assert!(
            err.contains("auto"),
            "the error must name the spelling we DO accept: {err}"
        );
    }

    #[test]
    fn frozen_core_rejects_a_negative_count() {
        let err = cfg_err("[mp2]\nfrozen_core = -1\n");
        assert!(err.contains(">= 0"), "{err}");
    }

    #[test]
    fn auto_frozen_core_resolves_against_the_molecule() {
        let cfg = cfg_with("[mp2]\nfrozen_core = \"auto\"\n").unwrap();
        // Water: O contributes its 1s, the two H nothing.
        assert_eq!(cfg.mp2.frozen_core.resolve(&water()), 1);
        // The same config on a different molecule gives a different count --
        // that is the entire point of "auto".
        let so2 = Molecule::parse_xyz(
            "3\nSO2\nS 0.0 0.0 0.0\nO 0.0 1.24 0.72\nO 0.0 -1.24 0.72\n",
            0,
            1,
        )
        .unwrap();
        assert_eq!(cfg.mp2.frozen_core.resolve(&so2), 5 + 1 + 1);
    }

    #[test]
    fn auto_frozen_core_follows_the_ecp() {
        // An ECP has already removed core orbitals from the MO space, so
        // "auto" must freeze only what is left -- freezing the full
        // small-core count would eat valence orbitals. Mirrors what
        // Molecule::apply_ecp does before the CLI resolves the key.
        let cfg = cfg_with("[mp2]\nfrozen_core = \"auto\"\n").unwrap();
        let mut hi = Molecule::parse_xyz("2\nHI\nI 0.0 0.0 0.0\nH 0.0 0.0 1.61\n", 0, 1).unwrap();
        assert_eq!(cfg.mp2.frozen_core.resolve(&hi), 23);
        hi.atoms[0].n_core_ecp = 28; // def2-ECP on iodine: 14 orbitals gone
        assert_eq!(cfg.mp2.frozen_core.resolve(&hi), 9);
    }

    #[test]
    fn validate_frozen_core_rejects_an_over_large_count() {
        // Water has 5 occupied orbitals; freezing 5 leaves nothing to
        // correlate. Caught at the config boundary, naming the section.
        let cfg = cfg_with("[mp2]\nfrozen_core = 5\n").unwrap();
        let err = cfg.validate_frozen_core(&water()).unwrap_err();
        assert!(err.contains("[mp2]"), "{err}");
        assert!(err.contains("nothing left to correlate"), "{err}");

        // ... and the same for the other two sections, so a stray key cannot
        // sail through just because the method family differs.
        let cfg = cfg_with("[rpa]\nfrozen_core = 9\n").unwrap();
        assert!(cfg
            .validate_frozen_core(&water())
            .unwrap_err()
            .contains("[rpa]"));
        let cfg = cfg_with("[gw]\nfrozen_core = 9\n").unwrap();
        assert!(cfg
            .validate_frozen_core(&water())
            .unwrap_err()
            .contains("[gw]"));
    }

    #[test]
    fn validate_frozen_core_names_auto_when_auto_is_at_fault() {
        // Li+ (2 electrons, 1 occupied orbital): the small-core convention
        // wants to freeze that one orbital. Better an error that says where
        // the number came from than a zero correlation energy.
        let cfg = cfg_with("[mp2]\nfrozen_core = \"auto\"\n").unwrap();
        let li_cation = Molecule::parse_xyz("1\nLi+\nLi 0.0 0.0 0.0\n", 1, 1).unwrap();
        let err = cfg.validate_frozen_core(&li_cation).unwrap_err();
        assert!(err.contains("auto"), "{err}");
    }

    #[test]
    fn validate_frozen_core_uses_the_minority_spin_count() {
        // CH3 radical (doublet): 9 electrons, 5 alpha / 4 beta occupied.
        // Freezing 4 leaves alpha with one correlated occupied but beta with
        // none -- the beta channel is the binding one.
        let ch3 = Molecule::parse_xyz(
            "4\nCH3\nC 0.0 0.0 0.0\nH 0.0 1.08 0.0\nH 0.94 -0.54 0.0\nH -0.94 -0.54 0.0\n",
            0,
            2,
        )
        .unwrap();
        assert!(cfg_with("[mp2]\nfrozen_core = 4\n")
            .unwrap()
            .validate_frozen_core(&ch3)
            .is_err());
        assert!(cfg_with("[mp2]\nfrozen_core = 1\n")
            .unwrap()
            .validate_frozen_core(&ch3)
            .is_ok());
    }

    #[test]
    fn validate_frozen_core_accepts_the_ordinary_cases() {
        for body in [
            "",
            "[mp2]\nfrozen_core = 0\n",
            "[mp2]\nfrozen_core = 1\n",
            "[mp2]\nfrozen_core = \"auto\"\n",
        ] {
            assert!(
                cfg_with(body)
                    .unwrap()
                    .validate_frozen_core(&water())
                    .is_ok(),
                "must accept: {body:?}"
            );
        }
        // A molecule with no electrons to freeze at all (H2) still passes with
        // the default, which is the `n_frozen > 0` guard doing its job.
        let h2 = Molecule::parse_xyz("2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", 0, 1).unwrap();
        assert!(cfg_with("[mp2]\nfrozen_core = \"auto\"\n")
            .unwrap()
            .validate_frozen_core(&h2)
            .is_ok());
        assert_eq!(
            cfg_with("[mp2]\nfrozen_core = \"auto\"\n")
                .unwrap()
                .mp2
                .frozen_core
                .resolve(&h2),
            0
        );
    }

    #[test]
    fn frozen_core_audit_line_is_printed_only_for_auto() {
        // An explicit count is already in the input file; an auto count is a
        // number nobody wrote down, so the run must report it.
        assert!(cfg_with("[mp2]\nfrozen_core = 1\n")
            .unwrap()
            .frozen_core_audit_lines(&water())
            .is_empty());
        let lines = cfg_with("[mp2]\nfrozen_core = \"auto\"\n[rpa]\nfrozen_core = \"auto\"\n")
            .unwrap()
            .frozen_core_audit_lines(&water());
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(
            lines[0].contains("[mp2]") && lines[0].contains('1'),
            "{lines:?}"
        );
        assert!(lines[1].contains("[rpa]"), "{lines:?}");
    }

    /// The `[optimize] coordinates` parser must be STRICT: an unrecognized
    /// value is an error, never a silent fall back to Cartesian. A user who
    /// typo'd the value asked for internals and must be told they did not get
    /// them — a silent default would make their iteration counts a mystery.
    #[test]
    fn optimize_coordinates_parser_is_strict() {
        use ferric_scf::optimize::CoordSystem;
        for good in ["cartesian", "CARTESIAN", " cart ", "Cart"] {
            assert_eq!(
                super::parse_coord_system(good).unwrap(),
                CoordSystem::Cartesian,
                "{good:?} should parse as Cartesian"
            );
        }
        for good in [
            "internal",
            "internals",
            "redundant-internal",
            "redundant_internal",
            "Internal",
        ] {
            assert_eq!(
                super::parse_coord_system(good).unwrap(),
                CoordSystem::RedundantInternal,
                "{good:?} should parse as RedundantInternal"
            );
        }
        // Near-misses and nonsense must ERROR, not silently default.
        for bad in [
            "",
            "internl",
            "redundant",
            "z-matrix",
            "delocalized",
            "true",
        ] {
            let r = super::parse_coord_system(bad);
            assert!(r.is_err(), "{bad:?} must be rejected, got {:?}", r.ok());
            let msg = r.unwrap_err();
            assert!(
                msg.contains("cartesian") && msg.contains("internal"),
                "the error must name the accepted values, got {msg:?}"
            );
        }
    }

    /// `[optimize] initial_hessian` and `trust_update` parse strictly: near
    /// misses error with the accepted values, and an absent key takes the
    /// library defaults (`None`, which is Lindh, and `Ratio`).
    #[test]
    fn optimize_search_option_parsers_are_strict() {
        use ferric_scf::optimize::{InitialHessian, TrustUpdate};
        assert_eq!(
            super::parse_initial_hessian("lindh").unwrap(),
            InitialHessian::Lindh
        );
        assert_eq!(
            super::parse_initial_hessian(" Simple ").unwrap(),
            InitialHessian::Simple
        );
        assert_eq!(
            super::parse_trust_update("ratio").unwrap(),
            TrustUpdate::Ratio
        );
        assert_eq!(
            super::parse_trust_update("FIXED").unwrap(),
            TrustUpdate::Fixed
        );
        for bad in ["", "lind", "schlegel", "true"] {
            let msg = super::parse_initial_hessian(bad).unwrap_err();
            assert!(
                msg.contains("simple") && msg.contains("lindh"),
                "{bad:?}: {msg:?}"
            );
        }
        for bad in ["", "rat", "nocedal", "1"] {
            let msg = super::parse_trust_update(bad).unwrap_err();
            assert!(
                msg.contains("fixed") && msg.contains("ratio"),
                "{bad:?}: {msg:?}"
            );
        }
        let cfg = super::OptimizeCfg::default();
        assert_eq!(cfg.search_options().unwrap(), (None, TrustUpdate::Ratio));
    }

    /// The `coordinates` key must actually reach the parsed [`Config`], and an
    /// absent key must leave it unset. Without this the strict parser above
    /// could be perfectly correct and simply never wired up.
    #[test]
    fn optimize_coordinates_key_is_accepted_by_the_toml_parser() {
        let cfg = cfg_with("[optimize]\ncoordinates = \"internal\"\n").unwrap();
        assert_eq!(cfg.optimize.coordinates.as_deref(), Some("internal"));

        let cfg = cfg_with("[optimize]\nmax_steps = 10\n").unwrap();
        assert_eq!(
            cfg.optimize.coordinates, None,
            "an absent key must stay None so the default applies"
        );

        // `deny_unknown_fields` must still reject a typo'd KEY name (as
        // opposed to a typo'd value, which `parse_coord_system` catches).
        assert!(
            cfg_with("[optimize]\ncoordinate = \"internal\"\n").is_err(),
            "a typo'd key must be rejected by deny_unknown_fields"
        );
    }

    /// A section with no keys lowers to the method crate's own defaults, so a
    /// default changed there reaches the CLI.
    #[test]
    fn unset_keys_take_the_method_crates_defaults() {
        let cfg = cfg_with("").unwrap();
        assert_eq!(
            cfg.gw.solver_config().unwrap(),
            ferric_gw::GwConfig::default()
        );
        let sos = ferric_mp2::laplace::SosMp2Config::default();
        assert_eq!(cfg.mp2.laplace_points(), sos.n_quad);
        let att = ferric_mp2::attenuated::AttenuatedMp2Config::default();
        assert_eq!(
            cfg.mp2.omega_per_angstrom() * ferric_core::units::BOHR_INV_PER_ANG_INV,
            att.omega
        );
        let d = ferric_scf::optimize::OptimizeConfig::default();
        for o in [
            cfg.optimize.search_config().unwrap(),
            cfg.optimize.periodic_search_config().unwrap(),
        ] {
            assert_eq!(o.max_steps, d.max_steps);
            assert_eq!(o.g_max_thresh, d.g_max_thresh);
            assert_eq!(o.g_rms_thresh, d.g_rms_thresh);
            assert_eq!(o.e_conv, d.e_conv);
            assert_eq!(o.trust_radius, d.trust_radius);
        }
    }

    #[test]
    fn optimize_scf_warm_start_key_parses_and_defaults_to_unset() {
        let cfg = cfg_with("[optimize]\nscf_warm_start = false\n").unwrap();
        assert_eq!(cfg.optimize.scf_warm_start, Some(false));
        let cfg = cfg_with("[optimize]\nmax_steps = 10\n").unwrap();
        assert_eq!(cfg.optimize.scf_warm_start, None);
        assert!(cfg_with("[optimize]\nscf_warm_start = \"yes\"\n").is_err());
    }

    #[test]
    fn frequencies_scf_warm_start_key_parses_and_defaults_to_unset() {
        let cfg = cfg_with("[frequencies]\nscf_warm_start = false\n").unwrap();
        assert_eq!(cfg.frequencies.scf_warm_start, Some(false));
        let cfg = cfg_with("[frequencies]\ndelta = 0.005\n").unwrap();
        assert_eq!(cfg.frequencies.scf_warm_start, None);
        assert!(cfg_with("[frequencies]\nscf_warm_start = 1\n").is_err());
    }
}

/// `[qmmm]` -- QM/MM embedding driven from TOML.
///
/// Until now QM/MM was reachable only from the Rust and Python APIs, so a CLI
/// user could not run an embedded calculation at all. This wires
/// [`ferric_scf::qmmm::QmmmSystem`] to the same `[method]` machinery every other
/// run uses: the QM region becomes the molecule that is solved, and the MM
/// region becomes the external potential it is solved in.
///
/// GEOMETRY AND CHARGES COME FROM A PQR, not from `[molecule].xyz`. An xyz has
/// no partial charges, and an MM region without charges is not an MM region --
/// it is a set of ignored coordinates. When `[qmmm]` is present, `pqr` supplies
/// BOTH the full-system geometry and the per-atom MM charges;
/// `[molecule].charge` and `.multiplicity` still apply, to the QM REGION.
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct QmmmCfg {
    /// PQR file: geometry (Angstrom) plus per-atom MM partial charges (e).
    /// PQR is the one common format carrying both, which is why it is the
    /// input here rather than xyz-plus-a-separate-charge-list.
    pub pqr: String,
    /// Zero-based indices of the atoms forming the QM region. Mutually
    /// exclusive with `qm_seeds`/`qm_radius_angstrom`.
    #[serde(default)]
    pub qm_indices: Vec<usize>,
    /// Seed atoms for a radial selection ("the ligand"). Requires
    /// `qm_radius_angstrom`.
    #[serde(default)]
    pub qm_seeds: Vec<usize>,
    /// Radius in ANGSTROM around `qm_seeds`, converted to Bohr internally.
    /// Stated in Angstrom because that is the unit a PQR is written in and the
    /// unit a pocket radius is quoted in.
    pub qm_radius_angstrom: Option<f64>,
    /// Bonds crossing the QM/MM boundary, as `[qm_atom, mm_atom]` index pairs.
    /// A covalent cut REQUIRES these -- without a link atom the QM region has
    /// a dangling valence.
    #[serde(default)]
    pub link_bonds: Vec<[usize; 2]>,
    /// Boundary-charge scheme for the `link_bonds` hosts: `"keep"`,
    /// `"delete-host"`, `"rc"` or `"rcd"`. Parsed by
    /// [`ferric_scf::qmmm::BoundaryChargeScheme::parse_config_str`], so an
    /// unknown value is a hard error rather than a silent default.
    ///
    /// **Defaults to `"delete-host"`, not `"keep"`.** Keeping the host charge
    /// puts a bare point charge inside the link atom's bond length (MEASURED
    /// 0.443 A on an ethane C-C cut) and a geometry optimization in that field
    /// then DIVERGES rather than failing loudly. `"keep"` stays selectable and
    /// is the right choice when the cut is not covalent.
    #[serde(default = "default_boundary_scheme")]
    pub boundary_scheme: String,
    /// Thole-damped polarizable embedding: the isotropic polarizability of
    /// each PQR atom in Angstrom^3, ONE ENTRY PER PQR ATOM in file order
    /// (0.0 = not a polarizable site), the CLI form of Python
    /// `QmmmSystem(polarizabilities_angstrom3=...)`. Atoms in the QM region
    /// are ignored, exactly as their `charge` is. Empty (the default) is the
    /// plain non-polarizable embedding, bit for bit. A nonempty list with no
    /// positive entry on an MM atom is an error (nothing would polarize).
    /// Energy runs on `rhf`, `uhf` and `ksdft` only; see
    /// [`Config::validate_cli_wired_keys`].
    #[serde(default)]
    pub polarizabilities_angstrom3: Vec<f64>,
    /// Thole damping parameter `a` of the polarizable sites (dimensionless).
    /// Absent = `ferric_scf::polarizable::DEFAULT_THOLE_A` (2.1304); `0.0`
    /// disables damping (the bare dipole-dipole tensor), the convention of
    /// Python `run_qmmm(thole_a=0.0)`. Needs `polarizabilities_angstrom3`.
    pub thole_a: Option<f64>,
    /// Which charges and sites a polarizable site ignores: `"molecule"`
    /// (default) = its own PQR residue (the residue sequence number), so a
    /// water's sites are not polarized by that water's own charges; `"none"`
    /// = no exclusions, right only for isolated sites such as ions. Parsed by
    /// [`ferric_scf::qmmm::PolarizationExclusions::parse_config_str`]. Needs
    /// `polarizabilities_angstrom3`.
    pub polarization_exclusions: Option<String>,
}

fn default_boundary_scheme() -> String {
    "delete-host".to_string()
}

/// One `ATOM`/`HETATM` record from a PQR file.
///
/// PQR is PDB with the occupancy and B-factor columns replaced by charge and
/// radius. It is whitespace-delimited in practice (the format has no strict
/// column spec once the charge/radius fields widen), which is how
/// `tools/active_site/pqr_parser.py` reads it and how this reader does too --
/// the two must agree, so they parse the same way.
#[derive(Debug, Clone)]
pub struct PqrAtom {
    pub name: String,
    /// The residue sequence field as written (`resSeq`), the molecule label
    /// of same-molecule polarization exclusion.
    pub res_seq: String,
    pub q: f64,
    /// Angstrom, as written in the file.
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

/// Element symbol from a PDB/PQR atom name (`CA` -> C, `HB2` -> H, `1HG1` -> H).
///
/// PDB naming puts a leading digit on some hydrogens, and the element is the
/// leading alphabetic run of what remains. Two-letter elements common in
/// biomolecular files are recognised explicitly; everything else takes the
/// first letter, which is right for C/N/O/S/P/H.
fn element_from_pqr_name(name: &str) -> String {
    let t = name.trim_start_matches(|c: char| c.is_ascii_digit());
    let alpha: String = t.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    let upper = alpha.to_ascii_uppercase();
    for two in ["CL", "BR", "NA", "MG", "ZN", "FE", "CA", "MN", "CU", "SE"] {
        // `CA` is ambiguous: an alpha carbon in a protein, calcium as an ion.
        // A 2-character NAME that is exactly the symbol is the ion; `CA` as a
        // backbone atom appears in a residue with other backbone atoms and is
        // 2 characters too, so this is genuinely ambiguous in PQR and we
        // resolve it as CARBON, which is overwhelmingly the common case in a
        // protein file. An ion-heavy system needs an explicit element column,
        // which PQR does not have.
        if upper == two && two != "CA" {
            let mut c = two.chars();
            let first = c.next().unwrap();
            return format!("{first}{}", c.next().unwrap().to_ascii_lowercase());
        }
    }
    upper
        .chars()
        .next()
        .map(|c| c.to_string())
        .unwrap_or_default()
}

/// Parse the `ATOM`/`HETATM` records of a PQR file.
///
/// Deliberately strict: a record whose field count is not 10 is an ERROR, not
/// a skipped line. A silently dropped atom changes the MM field without
/// changing anything a user would look at.
/// Molecule labels from the PQR residue field, numbered in order of first
/// appearance (read by same-molecule polarization exclusion).
fn pqr_residue_ids(atoms: &[PqrAtom]) -> Vec<usize> {
    let mut seen: Vec<&str> = Vec::new();
    atoms
        .iter()
        .map(|a| match seen.iter().position(|r| *r == a.res_seq) {
            Some(k) => k,
            None => {
                seen.push(&a.res_seq);
                seen.len() - 1
            }
        })
        .collect()
}

pub fn parse_pqr(path: &str) -> Result<Vec<PqrAtom>, ferric_core::FerricError> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        ferric_core::FerricError::General(format!("[qmmm] pqr: cannot read {path}: {e}"))
    })?;
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        if !(line.starts_with("ATOM") || line.starts_with("HETATM")) {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 10 {
            return Err(ferric_core::FerricError::General(format!(
                "[qmmm] pqr {path}:{}: expected 10 whitespace-separated fields \
                 (record serial name resName resSeq x y z charge radius), got {}: {line:?}",
                lineno + 1,
                f.len()
            )));
        }
        let num = |s: &str, what: &str| -> Result<f64, ferric_core::FerricError> {
            s.parse::<f64>().map_err(|_| {
                ferric_core::FerricError::General(format!(
                    "[qmmm] pqr {path}:{}: {what} {s:?} is not a number",
                    lineno + 1
                ))
            })
        };
        out.push(PqrAtom {
            name: f[2].to_string(),
            res_seq: f[4].to_string(),
            x: num(f[5], "x")?,
            y: num(f[6], "y")?,
            z: num(f[7], "z")?,
            q: num(f[8], "charge")?,
        });
    }
    if out.is_empty() {
        return Err(ferric_core::FerricError::General(format!(
            "[qmmm] pqr {path}: no ATOM/HETATM records"
        )));
    }
    Ok(out)
}

impl QmmmCfg {
    /// `polarizabilities_angstrom3` as one Bohr^3 entry per PQR atom (all
    /// 0.0 when the key is absent). A wrong length, or a negative or
    /// non-finite entry, is an error.
    fn polarizabilities_bohr3(&self, n_atoms: usize) -> Result<Vec<f64>, ferric_core::FerricError> {
        use ferric_core::units::ANGSTROM_TO_BOHR;
        if self.polarizabilities_angstrom3.is_empty() {
            if self.thole_a.is_some() {
                return Err(ferric_core::FerricError::General(
                    "[qmmm] thole_a needs polarizabilities_angstrom3: with no polarizable \
                     site it would be silently ignored"
                        .to_string(),
                ));
            }
            return Ok(vec![0.0; n_atoms]);
        }
        if let Some(a) = self.thole_a {
            if !(a.is_finite() && a >= 0.0) {
                return Err(ferric_core::FerricError::General(format!(
                    "[qmmm] thole_a must be finite and >= 0 (0.0 disables damping), got {a}"
                )));
            }
        }
        if self.polarizabilities_angstrom3.len() != n_atoms {
            return Err(ferric_core::FerricError::General(format!(
                "[qmmm] polarizabilities_angstrom3 has {} entries but {} has {n_atoms} atoms; \
                 give one per PQR atom (0.0 = not polarizable)",
                self.polarizabilities_angstrom3.len(),
                self.pqr
            )));
        }
        if let Some((i, a)) = self
            .polarizabilities_angstrom3
            .iter()
            .enumerate()
            .find(|(_, a)| !(a.is_finite() && **a >= 0.0))
        {
            return Err(ferric_core::FerricError::General(format!(
                "[qmmm] polarizabilities_angstrom3[{i}] = {a} must be finite and >= 0"
            )));
        }
        Ok(self
            .polarizabilities_angstrom3
            .iter()
            .map(|a| a * ANGSTROM_TO_BOHR.powi(3))
            .collect())
    }

    /// The Thole polarizable sites of `sys` (built by [`QmmmCfg::to_system`]
    /// from this section), or `None` for the plain embedding. The same
    /// construction as Python `run_qmmm`: `thole_a` absent is the default
    /// damping, `0.0` is no damping, the dipole p-shell exponent and the
    /// dense-solve ceiling are the library defaults.
    pub fn polarizable_embedding(
        &self,
        sys: &ferric_scf::qmmm::QmmmSystem,
    ) -> Result<Option<ferric_scf::polarizable::PolarizableSites>, String> {
        use ferric_scf::polarizable::DEFAULT_THOLE_A;
        use ferric_scf::qmmm::PolarizationExclusions;
        if self.polarizabilities_angstrom3.is_empty() {
            return Ok(None);
        }
        let thole_a = match self.thole_a {
            None => Some(DEFAULT_THOLE_A),
            Some(a) if a > 0.0 => Some(a),
            Some(_) => None,
        };
        let scheme = PolarizationExclusions::parse_config_str(
            self.polarization_exclusions
                .as_deref()
                .unwrap_or("molecule"),
        )
        .map_err(|e| format!("[qmmm] {e}"))?;
        let ids = sys
            .polarization_molecule_ids(scheme, None)
            .map_err(|e| format!("[qmmm] {e}"))?;
        sys.polarizable_embedding(thole_a, ids.as_deref())
            .map_err(|e| format!("[qmmm] {e}"))?
            .map(Some)
            .ok_or_else(|| {
                "[qmmm] polarizabilities_angstrom3 has no positive entry on an MM atom (entries \
                 on QM-region atoms are ignored), so nothing would polarize. Remove the key or \
                 give an MM atom a polarizability."
                    .to_string()
            })
    }

    /// Build the `QmmmSystem` this section describes.
    ///
    /// `qm_charge`/`qm_multiplicity` come from `[molecule]` and apply to the QM
    /// REGION, not the whole structure -- the MM atoms carry their own partial
    /// charges and are not part of the SCF.
    /// The QM region: explicit `qm_indices`, or every atom within
    /// `qm_radius_angstrom` of a `qm_seeds` atom.
    fn qm_selection(
        &self,
        have_indices: bool,
    ) -> Result<ferric_scf::qmmm::QmSelection, ferric_core::FerricError> {
        use ferric_core::units::ANGSTROM_TO_BOHR;
        use ferric_core::FerricError;
        use ferric_scf::qmmm::QmSelection;
        if have_indices {
            return Ok(QmSelection::Indices(self.qm_indices.clone()));
        }
        let r = self.qm_radius_angstrom.ok_or_else(|| {
            FerricError::General("[qmmm]: qm_seeds needs qm_radius_angstrom".to_string())
        })?;
        if self.qm_seeds.is_empty() {
            return Err(FerricError::General(
                "[qmmm]: qm_radius_angstrom needs qm_seeds to measure from".to_string(),
            ));
        }
        if !(r.is_finite() && r > 0.0) {
            return Err(FerricError::General(format!(
                "[qmmm]: qm_radius_angstrom must be finite and > 0, got {r}"
            )));
        }
        Ok(QmSelection::WithinRadius {
            seeds: self.qm_seeds.clone(),
            radius: r * ANGSTROM_TO_BOHR,
        })
    }

    pub fn to_system(
        &self,
        qm_charge: i32,
        qm_multiplicity: usize,
    ) -> Result<ferric_scf::qmmm::QmmmSystem, ferric_core::FerricError> {
        use ferric_core::FerricError;
        use ferric_scf::qmmm::{BoundaryChargeScheme, QmmmAtom, QmmmSystem};

        use ferric_core::units::ANGSTROM_TO_BOHR;

        let have_indices = !self.qm_indices.is_empty();
        let have_radial = !self.qm_seeds.is_empty() || self.qm_radius_angstrom.is_some();
        if have_indices && have_radial {
            return Err(FerricError::General(
                "[qmmm]: give EITHER qm_indices OR qm_seeds+qm_radius_angstrom, not both -- \
                 two selections would silently disagree about which atoms are quantum"
                    .to_string(),
            ));
        }
        if !have_indices && !have_radial {
            return Err(FerricError::General(
                "[qmmm]: no QM region selected; set qm_indices, or qm_seeds with \
                 qm_radius_angstrom"
                    .to_string(),
            ));
        }

        let atoms_pqr = parse_pqr(&self.pqr)?;
        let n = atoms_pqr.len();
        let alpha_bohr3 = self.polarizabilities_bohr3(n)?;
        // An atom name whose element cannot be resolved is a HARD ERROR, not
        // a Z = 0 atom. `unwrap_or(0)` used to be silent, and what it did
        // depended on where the atom landed: in the QM region the basis
        // lookup happened to catch it ("no basis shells for Z=0"), but in the
        // MM region nothing did -- MM atoms enter only through charge and
        // position, so a typo'd or unsupported element ran to completion and
        // printed an energy with no indication that a record was malformed.
        // Silently accepting one contradicts the strict-parse convention the
        // rest of this file follows.
        let atoms: Vec<QmmmAtom> = atoms_pqr
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let sym = element_from_pqr_name(&a.name);
                let z = ferric_core::elements::symbol_to_z(&sym).ok_or_else(|| {
                    FerricError::General(format!(
                        "[qmmm]: atom {i} in {} has name {:?}, whose element \
                         symbol {sym:?} is not a known element. PQR carries no \
                         element column, so the element is read from the atom \
                         name; rename the atom or use a format with an element \
                         column.",
                        self.pqr, a.name
                    ))
                })? as i32;
                Ok(QmmmAtom::new(
                    sym,
                    z,
                    a.x * ANGSTROM_TO_BOHR,
                    a.y * ANGSTROM_TO_BOHR,
                    a.z * ANGSTROM_TO_BOHR,
                    a.q,
                )
                .with_alpha(alpha_bohr3[i]))
            })
            .collect::<Result<Vec<_>, FerricError>>()?;

        let check = |label: &str, idx: usize| -> Result<(), FerricError> {
            if idx >= n {
                Err(FerricError::General(format!(
                    "[qmmm]: {label} index {idx} is out of range ({n} atoms in {})",
                    self.pqr
                )))
            } else {
                Ok(())
            }
        };
        for &i in &self.qm_indices {
            check("qm_indices", i)?;
        }
        for &i in &self.qm_seeds {
            check("qm_seeds", i)?;
        }

        let selection = self.qm_selection(have_indices)?;
        let mut sys = QmmmSystem::new(&atoms, selection, qm_charge, qm_multiplicity)?
            .with_residue_ids(pqr_residue_ids(&atoms_pqr))?;

        if !self.link_bonds.is_empty() {
            for b in &self.link_bonds {
                check("link_bonds", b[0])?;
                check("link_bonds", b[1])?;
            }
            let bonds: Vec<(usize, usize)> = self.link_bonds.iter().map(|b| (b[0], b[1])).collect();
            sys = sys.with_link_atoms(&bonds, ferric_scf::qmmm::DEFAULT_LINK_SCALE)?;
            let scheme = BoundaryChargeScheme::parse_config_str(&self.boundary_scheme)?;
            sys = sys.with_boundary_charges(&bonds, scheme)?;
        } else if self.boundary_scheme != "delete-host" {
            return Err(FerricError::General(format!(
                "[qmmm]: boundary_scheme = {:?} but no link_bonds were given. A boundary \
                 charge scheme only acts on the hosts of a covalent cut, so this setting \
                 would do nothing -- which is worse than an error, because it reads as \
                 though it did something.",
                self.boundary_scheme
            )));
        }
        Ok(sys)
    }
}

#[cfg(test)]
#[path = "config_doc_tests.rs"]
mod doc_tests;

#[cfg(test)]
#[path = "full_examples.rs"]
mod full_examples;

#[cfg(test)]
#[path = "shipped_examples.rs"]
mod shipped_examples;

/// Pure-config checks for the keys that wire Python-only capabilities into
/// the CLI (`[pcm]`, `[scf] stability_descent`, `[dft] grid_radial` /
/// `grid_angular`, smeared `[external_potential]` charges, `[mp2] oo_*` /
/// `terf_omega` / att-rimp2 `attenuator`+`r0`, `[gw] reference`). The
/// numerical CLI-vs-library equivalence of each is asserted end to end in
/// `crates/ferric-cli/tests/cli_wired_keys.rs`.
#[cfg(test)]
mod cli_wired_keys_tests {
    use super::*;

    fn cfg(kind: &str, task: &str, mult: usize, extra: &str) -> Config {
        let src = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\nmultiplicity = {mult}\n\
             [basis]\nname = \"sto-3g\"\n[method]\nkind = \"{kind}\"\ntask = \"{task}\"\n{extra}"
        );
        toml::from_str::<Config>(&src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"))
    }

    fn refused(c: &Config, needle: &str) {
        let e = c
            .validate_cli_wired_keys()
            .expect_err("config must be refused");
        assert!(e.contains(needle), "error must mention {needle:?}: {e}");
    }

    /// `[rpa]` under rs-mp2-rpa: the four keys it reads reach the dRPA
    /// configuration (unset keeps the library's 20 points at full rank), every
    /// other key is refused, and `[local]` reads none.
    #[test]
    fn rs_mp2_rpa_reads_its_rpa_keys_and_refuses_the_rest() {
        let c = |extra: &str| cfg("rs-mp2-rpa", "energy", 1, extra);
        let d = c("").rpa.rs_mp2_rpa_drpa(None).unwrap();
        assert_eq!((d.quadrature.n_points, d.trunc_thresh), (20, 0.0));
        assert_eq!(
            d.quadrature.scheme,
            ferric_rpa::config::QuadratureScheme::Elliptic
        );
        let set = c("[rpa]\nn_quad = 12\nu0 = 0.7\nquadrature = \"ct\"\ntrunc_thresh = 1e-5\n");
        set.validate_cli_wired_keys().unwrap();
        let d = set.rpa.rs_mp2_rpa_drpa(Some(7)).unwrap();
        assert_eq!((d.quadrature.n_points, d.quadrature.u0), (12, 0.7));
        assert_eq!(
            d.quadrature.scheme,
            ferric_rpa::config::QuadratureScheme::ChebyshevTan
        );
        assert_eq!((d.trunc_thresh, d.memory_budget_bytes), (1e-5, Some(7)));
        for line in [
            "auxbasis = \"cc-pvdz-ri\"",
            "frozen_core = 1",
            "eigensolver_conv_thresh = 1e-6",
            "chi0_sparsity = \"boys\"",
            "run_diagnostics = true",
            "export_npz = \"x.npz\"",
            "xc = \"PBE\"",
        ] {
            let key = line.split(' ').next().unwrap();
            refused(&c(&format!("[rpa]\n{line}\n")), key);
        }
        refused(
            &c("[rpa]\nn_quad = 12\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-6\n"),
            "[rpa] n_quad",
        );
    }

    // ---- [scf] save_reference / read_reference ----

    fn reference(c: &Config) -> Result<(), String> {
        c.validate_reference_io()
    }

    #[test]
    fn reference_keys_are_accepted_on_the_correlated_energy_kinds() {
        for (kind, mult) in [
            ("rimp2", 1),
            ("ccsd", 1),
            ("drpa", 1),
            ("gw", 1),
            ("tddft", 1),
            ("rimp2", 2),
            ("gw", 2),
            ("pdep-rpa", 2),
        ] {
            let save = cfg(kind, "energy", mult, "[scf]\nsave_reference = \"r.npz\"\n");
            reference(&save).unwrap_or_else(|e| panic!("{kind} save: {e}"));
            let read = cfg(
                kind,
                "energy",
                mult,
                "[scf]\nread_reference = \"r.npz\"\nread_reference_other_build = true\n",
            );
            reference(&read).unwrap_or_else(|e| panic!("{kind} read: {e}"));
            let reuse = cfg(
                kind,
                "energy",
                mult,
                "[scf]\nreference_file = \"r.npz\"\nread_reference_other_build = true\n",
            );
            reference(&reuse).unwrap_or_else(|e| panic!("{kind} reuse: {e}"));
        }
        // Neither key: nothing to check.
        reference(&cfg("rhf", "optimize", 1, "")).unwrap();
    }

    #[test]
    fn reference_keys_are_refused_where_no_shared_reference_is_solved() {
        let save = "[scf]\nsave_reference = \"r.npz\"\n";
        let read = "[scf]\nread_reference = \"r.npz\"\n";
        for (kind, task, mult, extra, needle) in [
            ("rhf", "energy", 1, save, "kind = \"rhf\""),
            ("ksdft", "energy", 1, save, "kind = \"ksdft\""),
            // Open-shell ksdft dispatches to the UKS route.
            ("ksdft", "energy", 2, read, "kind = \"uhf\""),
            ("uhf", "energy", 2, save, "kind = \"uhf\""),
            ("rohf", "energy", 2, read, "kind = \"rohf\""),
            ("b2plyp", "energy", 1, save, "double hybrid"),
            ("wb97x-l-v", "energy", 1, read, "double hybrid"),
            ("casscf", "energy", 1, save, "its own reference SCF"),
            ("opmp3", "energy", 1, read, "its own reference SCF"),
            ("rimp2", "optimize", 1, save, "task = \"energy\" only"),
            ("rimp2", "frequencies", 1, read, "task = \"energy\" only"),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nsave_reference = \"a\"\nread_reference = \"b\"\n",
                "cannot both be set",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nread_reference_other_build = true\n",
                "read only with",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nsave_reference = \"a\"\nread_reference_other_build = true\n",
                "read only with",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nsave_reference = \" \"\n",
                "empty string",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nread_reference = \"a\"\ncheck_stability = true\n",
                "check_stability",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nread_reference = \"a\"\nstability_descent = true\n",
                "stability_descent",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nreference_file = \"a\"\nsave_reference = \"b\"\n",
                "cannot both be set",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nreference_file = \"a\"\nread_reference = \"b\"\n",
                "cannot both be set",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nreference_file = \"\"\n",
                "empty string",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[scf]\nreference_file = \"a\"\ncheck_stability = true\n",
                "check_stability",
            ),
            (
                "rhf",
                "energy",
                1,
                "[scf]\nreference_file = \"a\"\n",
                "kind = \"rhf\"",
            ),
            (
                "rimp2",
                "optimize",
                1,
                "[scf]\nreference_file = \"a\"\n",
                "task = \"energy\" only",
            ),
        ] {
            let e = reference(&cfg(kind, task, mult, extra))
                .expect_err(&format!("{kind}/{task}/{mult}: {extra}"));
            assert!(e.contains(needle), "{kind}/{task}: {e}");
        }
        // Saving a reference whose run also checks stability is fine: the
        // verdict is simply not stored.
        reference(&cfg(
            "rimp2",
            "energy",
            1,
            "[scf]\nsave_reference = \"a\"\ncheck_stability = true\n",
        ))
        .unwrap();
    }

    // ---- [pcm] ----

    #[test]
    fn pcm_solvent_and_epsilon_build_the_same_config() {
        let a = cfg("rhf", "energy", 1, "[pcm]\nsolvent = \"Water\"\n");
        let b = cfg(
            "rhf",
            "energy",
            1,
            "[pcm]\nepsilon = 78.4\nlebedev_order = 110\n",
        );
        let pa = a.pcm.as_ref().unwrap().to_pcm_config().unwrap();
        let pb = b.pcm.as_ref().unwrap().to_pcm_config().unwrap();
        assert_eq!(pa.epsilon, pb.epsilon);
        assert_eq!(pa.lebedev_order, pb.lebedev_order);
        assert_eq!(pa.vdw_scale, ferric_pcm::PcmConfig::water().vdw_scale);
        a.validate_cli_wired_keys().unwrap();
    }

    #[test]
    fn pcm_values_are_strict() {
        for (body, needle) in [
            ("[pcm]\n", "needs epsilon"),
            (
                "[pcm]\nepsilon = 4.0\nsolvent = \"thf\"\n",
                "both epsilon and solvent",
            ),
            ("[pcm]\nsolvent = \"watr\"\n", "not recognised"),
            ("[pcm]\nepsilon = 1.0\n", "must be > 1.0"),
            ("[pcm]\nepsilon = nan\n", "finite"),
            (
                "[pcm]\nsolvent = \"water\"\nlebedev_order = 195\n",
                "lebedev_order",
            ),
        ] {
            refused(&cfg("rhf", "energy", 1, body), needle);
        }
        // A typo'd key is a parse error (deny_unknown_fields).
        let src = "[molecule]\nxyz = \"x.xyz\"\n[basis]\nname = \"sto-3g\"\n\
                   [method]\nkind = \"rhf\"\n[pcm]\nsolvnt = \"water\"\n";
        assert!(toml::from_str::<Config>(src).is_err());
    }

    /// COSMO has no analytic gradient: every gradient-consuming task refuses
    /// it at load; energy stays accepted. Removing the `[cosmo]` guard in
    /// `validate_cli_wired_keys` fails the `refused` calls.
    #[test]
    fn cosmo_has_no_gradient_so_only_energy_is_accepted() {
        let body = "[cosmo]\nepsilon = 78.39\n";
        for kind in ["rhf", "uhf", "rohf", "ksdft"] {
            cfg(kind, "energy", 1, body)
                .validate_cli_wired_keys()
                .unwrap_or_else(|e| panic!("{kind} energy: {e}"));
            for task in ["optimize", "frequencies"] {
                refused(&cfg(kind, task, 1, body), "COSMO has no analytic gradient");
            }
        }
    }

    #[test]
    fn pcm_scope_is_scf_kinds_and_pdep_rpa_on_energy() {
        for kind in ["rhf", "uhf", "rohf", "ksdft", "pdep-rpa"] {
            cfg(kind, "energy", 1, "[pcm]\nsolvent = \"water\"\n")
                .validate_cli_wired_keys()
                .unwrap_or_else(|e| panic!("{kind}: {e}"));
        }
        refused(
            &cfg("rimp2", "energy", 1, "[pcm]\nsolvent = \"water\"\n"),
            "wired for method.kind",
        );
        for kind in ["rhf", "uhf", "rohf", "ksdft"] {
            cfg(kind, "optimize", 1, "[pcm]\nsolvent = \"water\"\n")
                .validate_cli_wired_keys()
                .unwrap_or_else(|e| panic!("{kind} optimize: {e}"));
        }
        refused(
            &cfg("rhf", "frequencies", 1, "[pcm]\nsolvent = \"water\"\n"),
            "gradient term is wired into task = \"optimize\"",
        );
        refused(
            &cfg("pdep-rpa", "optimize", 1, "[pcm]\nsolvent = \"water\"\n"),
            "gradient term is wired into task = \"optimize\"",
        );
        refused(
            &cfg(
                "rhf",
                "energy",
                1,
                "[pcm]\nsolvent = \"water\"\n[cosmo]\nepsilon = 78.39\n",
            ),
            "solvating the molecule twice",
        );
        refused(
            &cfg(
                "pdep-rpa",
                "energy",
                1,
                "[pcm]\nsolvent = \"water\"\n[rpa]\nexport_npz = \"x.npz\"\n",
            ),
            "export_npz",
        );
    }

    // ---- [scf] stability_descent ----

    #[test]
    fn stability_descent_is_rhf_uhf_ksdft_on_energy_only() {
        let sd = "[scf]\nstability_descent = true\n";
        for (kind, mult) in [
            ("uhf", 3),
            ("uhf", 1),
            ("ksdft", 3),
            ("ksdft", 1),
            ("rhf", 1),
        ] {
            cfg(kind, "energy", mult, sd)
                .validate_cli_wired_keys()
                .unwrap_or_else(|e| panic!("{kind} mult {mult}: {e}"));
        }
        refused(
            &cfg("rohf", "energy", 3, sd),
            "ROHF/ROKS has no implemented",
        );
        refused(&cfg("rimp2", "energy", 1, sd), "\"rhf\", \"uhf\" and");
        refused(&cfg("uhf", "optimize", 3, sd), "task = \"energy\" only");
        refused(&cfg("rhf", "optimize", 1, sd), "task = \"energy\" only");
        // Default off.
        assert!(!cfg("uhf", "energy", 3, "").scf.stability_descent);
    }

    // ---- [scf] symmetry / irrep_nelec ----

    #[test]
    fn symmetry_is_closed_shell_rhf_or_rks_energy_only() {
        let on = "[scf]\nsymmetry = true\nirrep_nelec = { A1 = 4, B2 = 2 }\n";
        let c = cfg("rhf", "energy", 1, on);
        c.validate_cli_wired_keys().unwrap();
        assert_eq!(c.scf.irrep_nelec.as_ref().unwrap()["A1"], 4);
        let sym = "[scf]\nsymmetry = true\n";
        refused(&cfg("rhf", "optimize", 1, sym), "task = \"energy\" only");
        refused(&cfg("rhf", "frequencies", 1, sym), "task = \"energy\" only");
        refused(&cfg("uhf", "energy", 3, sym), "kind = \"rhf\"");
        refused(&cfg("rimp2", "energy", 1, sym), "kind = \"rhf\"");
        refused(&cfg("rhf", "energy", 3, sym), "closed-shell singlets");
        // Closed-shell RKS is wired: rhf + [dft] functional, and ksdft.
        let rks = "[scf]\nsymmetry = true\n[dft]\nfunctional = \"PBE\"\n";
        cfg("rhf", "energy", 1, rks)
            .validate_cli_wired_keys()
            .unwrap();
        cfg("ksdft", "energy", 1, rks)
            .validate_cli_wired_keys()
            .unwrap();
        refused(
            &cfg(
                "ksdft",
                "energy",
                1,
                "[scf]\nsymmetry = true\n[dft]\nfunctional = \"PBE\"\ndispersion = \"d3bj\"\n",
            ),
            "[dft] dispersion",
        );
        refused(&cfg("ksdft", "energy", 3, rks), "closed-shell singlets");
        refused(&cfg("ksdft", "optimize", 1, rks), "task = \"energy\" only");
        refused(
            &cfg("rhf", "energy", 1, "[scf]\nirrep_nelec = { A1 = 4 }\n"),
            "requires [scf] symmetry",
        );
        for (extra, key) in [
            ("df_guess = true\n", "df_guess"),
            ("df_increments = true\n", "df_increments"),
            ("soscf = true\n", "soscf"),
            ("aurora = true\n", "aurora"),
            ("stability_descent = true\n", "check_stability"),
            ("mom_after_iter = 2\n", "mom_after_iter"),
            ("mom_reference = \"previous\"\n", "mom_reference"),
            ("k_builder = \"cosx\"\n", "cosx"),
            ("[[scf.ladder]]\nmax_iter = 3\n", "[[scf.ladder]]"),
        ] {
            let src = format!("[scf]\nsymmetry = true\n{extra}");
            refused(&cfg("rhf", "energy", 1, &src), key);
        }
        // Default off: no refusal for any kind.
        let off = cfg("uhf", "energy", 3, "");
        off.validate_cli_wired_keys().unwrap();
        assert!(!off.scf.symmetry && off.scf.irrep_nelec.is_none());
    }

    // ---- [scf] aurora / trah_trigger ----

    #[test]
    fn accelerator_keys_are_scoped_and_default_off() {
        let c = cfg(
            "rhf",
            "energy",
            1,
            "[scf]\naurora = true\ntrah_trigger = 0.01\n",
        );
        c.validate_cli_wired_keys().unwrap();
        assert!(c.scf.aurora && c.scf.trah_trigger == Some(0.01));
        let d = cfg("rhf", "energy", 1, "");
        assert!(!d.scf.aurora && d.scf.trah_trigger.is_none());
        cfg("uhf", "energy", 3, "[scf]\ntrah_trigger = 0.01\n")
            .validate_cli_wired_keys()
            .unwrap();
        refused(
            &cfg("uhf", "energy", 3, "[scf]\naurora = true\n"),
            "closed-shell RHF only",
        );
        refused(
            &cfg("rhf", "energy", 3, "[scf]\naurora = true\n"),
            "closed-shell RHF only",
        );
        refused(
            &cfg("ksdft", "energy", 1, "[scf]\naurora = true\n"),
            "closed-shell RHF only",
        );
        refused(
            &cfg("rohf", "energy", 3, "[scf]\ntrah_trigger = 0.01\n"),
            "\"rhf\" and \"uhf\" only",
        );
        refused(
            &cfg("rhf", "energy", 1, "[scf]\ntrah_trigger = 0.0\n"),
            "positive",
        );
    }

    /// The CLI text is pinned byte for byte: `[scf] ` + the
    /// `InvalidTrahTrigger` Display shared with the Python frontend.
    #[test]
    fn trah_trigger_refusal_message_is_exact() {
        for (toml, shown) in [
            ("0.0", "0"),
            ("-0.5", "-0.5"),
            ("nan", "NaN"),
            ("inf", "inf"),
        ] {
            let c = cfg(
                "rhf",
                "energy",
                1,
                &format!("[scf]\ntrah_trigger = {toml}\n"),
            );
            let e = c.validate_cli_wired_keys().expect_err("must be refused");
            assert_eq!(
                e,
                format!("[scf] trah_trigger must be a positive number, got {shown}")
            );
        }
    }

    // ---- [dft] grid_radial / grid_angular ----

    #[test]
    fn grid_keys_build_the_python_equivalent_grid() {
        let c = cfg(
            "ksdft",
            "energy",
            1,
            "[dft]\nfunctional = \"PBE\"\ngrid_radial = 99\ngrid_angular = 302\n",
        );
        c.validate_dft_section().unwrap();
        c.validate_cli_wired_keys().unwrap();
        let g = c.dft.grid_config(None, None).unwrap().unwrap();
        let sized = ferric_dft::grid::AtomicGridConfig::production_sized(99, 302);
        assert_eq!((g.n_radial, g.n_angular, g.prune), (99, 302, sized.prune));
        assert_eq!(g.weight_cut, sized.weight_cut);
        // One key alone keeps the other at the production default.
        let c = cfg("ksdft", "energy", 1, "[dft]\ngrid_angular = 302\n");
        let g = c.dft.grid_config(None, None).unwrap().unwrap();
        let d = ferric_dft::grid::AtomicGridConfig::production();
        assert_eq!((g.n_radial, g.n_angular), (d.n_radial, 302));
        // No key at all: None, which every KS path resolves to the production grid.
        assert!(cfg("ksdft", "energy", 1, "")
            .dft
            .grid_config(None, None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn grid_keys_are_refused_where_they_cannot_apply() {
        let bad_ang = cfg(
            "ksdft",
            "energy",
            1,
            "[dft]\nfunctional = \"PBE\"\ngrid_angular = 147\n",
        );
        let e = bad_ang.validate_dft_section().unwrap_err();
        assert!(e.contains("not a supported Lebedev order"), "{e}");
        for n_ang in [974, 1202] {
            let c = cfg(
                "ksdft",
                "energy",
                1,
                &format!("[dft]\nfunctional = \"PBE\"\ngrid_angular = {n_ang}\n"),
            );
            c.validate_dft_section().unwrap();
            assert_eq!(
                c.dft.grid_config(None, None).unwrap().unwrap().n_angular,
                n_ang
            );
        }
        let zero = cfg(
            "ksdft",
            "energy",
            1,
            "[dft]\nfunctional = \"PBE\"\ngrid_radial = 0\n",
        );
        assert!(zero.validate_dft_section().unwrap_err().contains("> 0"));
        let hf = cfg("rhf", "energy", 1, "[dft]\ngrid_radial = 99\n");
        assert!(hf
            .validate_dft_section()
            .unwrap_err()
            .contains("no Kohn-Sham grid"));
        // A custom grid is differentiated on that grid, so optimize is allowed.
        cfg("ksdft", "optimize", 1, "[dft]\ngrid_radial = 99\n")
            .validate_cli_wired_keys()
            .unwrap();
        let gw = cfg(
            "gw",
            "energy",
            1,
            "[dft]\ngrid_radial = 99\n[rpa]\nxc = \"PBE\"\n",
        );
        assert!(gw.validate_dft_section().unwrap_err().contains("gw"));
    }

    // ---- [dft] grid_partition ----

    /// `[dft] grid_partition` parses strictly and lands on the grid config:
    /// absent keeps the production grid (`None`, whose partition is
    /// `DEFAULT_PARTITION`); `"becke"` and `"ssf"` (or `"stratmann"`) build the
    /// production sizes on that partition, and keep it beside the other grid
    /// keys; an unknown value is an error; and it is refused on a kind with no
    /// KS grid and on `gw`.
    #[test]
    fn grid_partition_parses_strictly() {
        use ferric_dft::becke::PartitionScheme;
        let c = cfg("ksdft", "energy", 1, "[dft]\nfunctional = \"PBE\"\n");
        assert!(c.dft.grid_config(None, None).unwrap().is_none());
        assert_eq!(
            ferric_dft::grid::AtomicGridConfig::production().partition,
            ferric_dft::grid::DEFAULT_PARTITION
        );
        for (value, want) in [
            ("becke", PartitionScheme::Becke),
            ("ssf", PartitionScheme::Ssf),
            ("stratmann", PartitionScheme::Ssf),
            ("Becke", PartitionScheme::Becke),
        ] {
            let c = cfg(
                "ksdft",
                "energy",
                1,
                &format!("[dft]\nfunctional = \"PBE\"\ngrid_partition = \"{value}\"\n"),
            );
            c.validate_dft_section().unwrap();
            c.validate_cli_wired_keys().unwrap();
            let g = c.dft.grid_config(None, None).unwrap().unwrap();
            let d = ferric_dft::grid::AtomicGridConfig::production();
            assert_eq!(
                (g.n_radial, g.n_angular, g.prune, g.weight_cut),
                (d.n_radial, d.n_angular, d.prune, d.weight_cut),
                "{value}"
            );
            assert_eq!(g.partition, want, "{value}");
        }
        // Beside the other grid keys.
        let c = cfg(
            "ksdft",
            "optimize",
            1,
            "[dft]\ngrid_radial = 99\ngrid_angular = 434\ngrid_partition = \"becke\"\n",
        );
        c.validate_cli_wired_keys().unwrap();
        let g = c.dft.grid_config(None, None).unwrap().unwrap();
        assert_eq!((g.n_radial, g.n_angular), (99, 434));
        assert_eq!(g.partition, PartitionScheme::Becke);
        // A size key alone keeps the production partition.
        let c = cfg("ksdft", "energy", 1, "[dft]\ngrid_angular = 434\n");
        let g = c.dft.grid_config(None, None).unwrap().unwrap();
        assert_eq!(g.partition, ferric_dft::grid::DEFAULT_PARTITION);
        // Unknown values are errors.
        let c = cfg(
            "ksdft",
            "energy",
            1,
            "[dft]\nfunctional = \"PBE\"\ngrid_partition = \"hirshfeld\"\n",
        );
        let e = c.validate_dft_section().unwrap_err();
        assert!(e.contains("grid_partition"), "{e}");
        assert!(c.dft.grid_config(None, None).is_err());
        // No KS grid to partition, and gw's fixed v_xc grid.
        let e = cfg("rhf", "energy", 1, "[dft]\ngrid_partition = \"becke\"\n")
            .validate_dft_section()
            .unwrap_err();
        assert!(e.contains("no Kohn-Sham grid"), "{e}");
        let e = cfg("gw", "energy", 1, "[dft]\ngrid_partition = \"becke\"\n")
            .validate_dft_section()
            .unwrap_err();
        assert!(e.contains("grid_partition"), "{e}");
    }

    // ---- [dft] grid_weight_cut ----

    /// `[dft] grid_weight_cut` parses strictly: absent (and `0`) is no cutoff
    /// and keeps the default-grid `None`; a valid value lands on the grid
    /// config alone or next to the other grid keys; negative / NaN / infinite
    /// values are errors (never a silent "off"); and a cutoff on a kind with no
    /// KS grid, or on `gw`, is refused like the size keys.
    #[test]
    fn grid_weight_cut_parses_strictly() {
        // Absent: no cutoff, and no explicit grid config at all.
        let c = cfg("ksdft", "energy", 1, "[dft]\nfunctional = \"PBE\"\n");
        assert!(c.dft.grid_weight_cut.is_none());
        assert!(c.dft.grid_config(None, None).unwrap().is_none());

        // Present and valid: the production grid with this cutoff.
        let c = cfg(
            "ksdft",
            "energy",
            1,
            "[dft]\nfunctional = \"PBE\"\ngrid_weight_cut = 1e-14\n",
        );
        c.validate_dft_section().unwrap();
        c.validate_cli_wired_keys().unwrap();
        let g = c.dft.grid_config(None, None).unwrap().unwrap();
        let d = ferric_dft::grid::AtomicGridConfig::production();
        assert_eq!(
            (g.n_radial, g.n_angular, g.prune),
            (d.n_radial, d.n_angular, d.prune)
        );
        assert_eq!(g.weight_cut, Some(1e-14));
        // Next to the other grid keys and a prune scheme.
        let c = cfg(
            "ksdft",
            "energy",
            1,
            "[dft]\ngrid_radial = 99\ngrid_angular = 302\ngrid_prune = \"nwchem\"\ngrid_weight_cut = 1e-12\n",
        );
        let g = c
            .dft
            .grid_config(Some(ferric_dft::prune::PruneScheme::NwchemLike), None)
            .unwrap()
            .unwrap();
        assert_eq!((g.n_radial, g.n_angular), (99, 302));
        assert_eq!(g.prune, Some(ferric_dft::prune::PruneScheme::NwchemLike));
        assert_eq!(g.weight_cut, Some(1e-12));
        // Optimize differentiates the cut energy: allowed.
        cfg("ksdft", "optimize", 1, "[dft]\ngrid_weight_cut = 1e-14\n")
            .validate_cli_wired_keys()
            .unwrap();

        // Zero (float or integer TOML) is "off": the production grid without a
        // cutoff, and harmless on a kind with no KS grid.
        for zero in ["0.0", "0"] {
            let c = cfg(
                "rhf",
                "energy",
                1,
                &format!("[dft]\ngrid_weight_cut = {zero}\n"),
            );
            assert_eq!(c.dft.grid_weight_cut(), Ok(None), "{zero}");
            let g = c.dft.grid_config(None, None).unwrap().unwrap();
            assert_eq!(g.weight_cut, None, "{zero}");
            assert_eq!(
                g.prune,
                ferric_dft::grid::AtomicGridConfig::production().prune,
                "{zero}"
            );
            c.validate_dft_section().unwrap();
        }

        // Invalid values: hard errors from both the accessor and the grid build.
        for bad in ["-1e-14", "nan", "inf", "-inf"] {
            let c = cfg(
                "ksdft",
                "energy",
                1,
                &format!("[dft]\nfunctional = \"PBE\"\ngrid_weight_cut = {bad}\n"),
            );
            let e = c.dft.grid_weight_cut().unwrap_err();
            assert!(e.contains("grid_weight_cut"), "{bad}: {e}");
            assert!(c.dft.grid_config(None, None).is_err(), "{bad}");
            assert!(c.validate_dft_section().is_err(), "{bad}");
        }

        // A string is not a number: the TOML itself is rejected.
        assert!(toml::from_str::<Config>(
            "[molecule]\nxyz = \"water.xyz\"\n[basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"ksdft\"\n[dft]\ngrid_weight_cut = \"1e-14\"\n"
        )
        .is_err());

        // No KS grid to cut, and gw's v_xc on the default grid: refused.
        let hf = cfg("rhf", "energy", 1, "[dft]\ngrid_weight_cut = 1e-14\n");
        assert!(hf
            .validate_dft_section()
            .unwrap_err()
            .contains("no Kohn-Sham grid"));
        let gw = cfg(
            "gw",
            "energy",
            1,
            "[dft]\ngrid_weight_cut = 1e-14\n[rpa]\nxc = \"PBE\"\n",
        );
        assert!(gw.validate_dft_section().unwrap_err().contains("gw"));
        // "Off" values still move a gw reference off the default grid.
        for key in ["grid_prune = \"none\"", "grid_weight_cut = 0"] {
            let gw = cfg(
                "gw",
                "energy",
                1,
                &format!("[dft]\n{key}\n[rpa]\nxc = \"PBE\"\n"),
            );
            let e = gw.validate_dft_section().unwrap_err();
            assert!(e.contains("gw"), "{key}: {e}");
        }
    }

    // ---- smeared [external_potential] charges ----

    #[test]
    fn a_width_makes_a_charge_smeared_and_is_validated() {
        let c = cfg(
            "rhf",
            "energy",
            1,
            "[[external_potential.point_charges]]\nq = 0.5\nx = 0.0\ny = 0.0\nz = 5.0\n\
             [[external_potential.point_charges]]\nq = -0.3\nx = 1.0\ny = 0.0\nz = 6.0\nwidth = 0.8\n",
        );
        c.external_potential.validate().unwrap();
        let ep = c.external_potential.to_external_potential().unwrap();
        assert_eq!(ep.point_charges.len(), 1);
        assert_eq!(ep.point_charges[0].q, 0.5);
        assert_eq!(ep.smeared_charges.len(), 1);
        let s = ep.smeared_charges[0];
        assert_eq!((s.q, s.x, s.z, s.width), (-0.3, 1.0, 6.0, 0.8));
        for w in ["0.0", "-1.0", "nan", "inf"] {
            let c = cfg(
                "rhf",
                "energy",
                1,
                &format!(
                    "[[external_potential.point_charges]]\nq = 1.0\nx = 0.0\ny = 0.0\n\
                     z = 5.0\nwidth = {w}\n"
                ),
            );
            let e = c.external_potential.validate().unwrap_err();
            assert!(e.contains("point_charges[0]") && e.contains("width"), "{e}");
        }
    }

    // ---- [mp2] oo_* ----

    #[test]
    fn oo_keys_are_oo_rimp2_only_and_range_checked() {
        let oo = "[mp2]\noo_max_iter = 50\noo_grad_conv = 1e-6\noo_level_shift = 0.2\n\
                  oo_diis_size = 4\n";
        cfg("oo-rimp2", "energy", 1, oo)
            .validate_cli_wired_keys()
            .unwrap();
        cfg("oo-rimp2", "energy", 2, oo)
            .validate_cli_wired_keys()
            .unwrap();
        refused(&cfg("rimp2", "energy", 1, oo), "oo-rimp2\" only");
        for (body, needle) in [
            ("[mp2]\noo_max_iter = 0\n", "oo_max_iter"),
            ("[mp2]\noo_diis_size = 0\n", "oo_diis_size"),
            ("[mp2]\noo_grad_conv = 0.0\n", "oo_grad_conv"),
            ("[mp2]\noo_level_shift = -0.1\n", "oo_level_shift"),
        ] {
            refused(&cfg("oo-rimp2", "energy", 1, body), needle);
        }
    }

    // ---- [mp2] terf_omega / att-rimp2 attenuator ----

    #[test]
    fn rs_scan_keys_are_strict() {
        cfg(
            "rs-mp2-rpa",
            "energy",
            1,
            "[mp2]\nomega_scan = [0.2, 0.42]\nformulations = [\"lr-rings\", \"mixed-rings\"]\n",
        )
        .validate_cli_wired_keys()
        .unwrap();
        for (body, needle) in [
            ("[mp2]\nomega_scan = []\n", "non-empty"),
            (
                "[mp2]\nomega_scan = [0.2, -1.0]\n",
                "non-empty list of finite",
            ),
            (
                "[mp2]\nomega_scan = [0.2]\nomega = 0.4\n",
                "mutually exclusive",
            ),
            (
                "[mp2]\nomega_scan = [0.2]\nr0_sweep = [1.0]\n",
                "mutually exclusive",
            ),
            ("[mp2]\nformulations = []\n", "must not be empty"),
            ("[mp2]\nformulations = [\"t\"]\n", "unknown"),
            (
                "[mp2]\nformulations = [\"lr-rings\", \"lr-rings\"]\n",
                "twice",
            ),
            (
                "[mp2]\nformulations = [\"lr-rings\"]\nformulation = \"lr-rings\"\n",
                "mutually exclusive",
            ),
        ] {
            refused(&cfg("rs-mp2-rpa", "energy", 1, body), needle);
        }
        refused(
            &cfg("rimp2", "energy", 1, "[mp2]\nomega_scan = [0.2]\n"),
            "rs-mp2-rpa",
        );
    }

    #[test]
    fn rs_mp2_rpa_earlier_formulation_names_select_the_same_run() {
        use ferric_rpa::RsMp2RpaFormulation::{LrRings, MixedRings};
        let run = |mp2: &str| cfg("rs-mp2-rpa", "energy", 1, &format!("[mp2]\n{mp2}\n"));
        for (mp2, want) in [
            ("omega = 0.42", vec![LrRings]),
            ("formulation = \"lr-rings\"", vec![LrRings]),
            ("formulation = \"delta-lr\"", vec![LrRings]),
            ("formulation = \"mixed-rings\"", vec![MixedRings]),
            ("formulation = \"coupled-rings\"", vec![MixedRings]),
            (
                "formulations = [\"coupled-rings\", \"lr-rings\"]",
                vec![MixedRings, LrRings],
            ),
            (
                "formulation = \"delta-lr\"\nlr_aux_threshold = 1e-2",
                vec![LrRings],
            ),
        ] {
            let c = run(mp2);
            c.validate_cli_wired_keys()
                .unwrap_or_else(|e| panic!("{mp2}: {e}"));
            assert_eq!(c.mp2.rs_formulations(), Ok(want), "{mp2}");
        }
        // One formulation under both of its names is a repeat.
        refused(&run("formulations = [\"lr-rings\", \"delta-lr\"]"), "twice");
        // The drivers index the list, so an empty one is an error here too.
        let empty = run("formulations = []");
        refused(&empty, "[mp2] formulations must not be empty");
        assert_eq!(
            empty.mp2.rs_formulations(),
            Err("[mp2] formulations must not be empty".to_string())
        );
        let e = run("formulation = \"split\"")
            .mp2
            .rs_formulations()
            .unwrap_err();
        assert!(e.contains("\"lr-rings\" or \"mixed-rings\""), "{e}");
    }

    #[test]
    fn rs_scan_both_needs_omega_scan_and_r0_sweep() {
        cfg(
            "rs-mp2-rpa",
            "energy",
            1,
            "[mp2]\nattenuator = \"both\"\nomega_scan = [0.2]\nr0_sweep = [1.0]\n",
        )
        .validate_cli_wired_keys()
        .unwrap();
        for body in [
            "[mp2]\nattenuator = \"both\"\nr0_sweep = [1.0]\n",
            "[mp2]\nattenuator = \"both\"\nomega_scan = [0.2]\n",
        ] {
            refused(&cfg("rs-mp2-rpa", "energy", 1, body), "needs omega_scan");
        }
    }

    #[test]
    fn terf_omega_needs_rs_mp2_rpa_with_terf() {
        cfg(
            "rs-mp2-rpa",
            "energy",
            1,
            "[mp2]\nattenuator = \"terf\"\nterf_omega = 0.5\n",
        )
        .validate_cli_wired_keys()
        .unwrap();
        refused(
            &cfg("rs-mp2-rpa", "energy", 1, "[mp2]\nterf_omega = 0.5\n"),
            "attenuator = \"terf\" only",
        );
        refused(
            &cfg(
                "att-rimp2",
                "energy",
                1,
                "[mp2]\natt_operator = \"terfc\"\nterf_omega = 0.5\n",
            ),
            "rs-mp2-rpa",
        );
        refused(
            &cfg(
                "rs-mp2-rpa",
                "energy",
                1,
                "[mp2]\nattenuator = \"terf\"\nterf_omega = -1.0\n",
            ),
            "finite and > 0",
        );
    }

    #[test]
    fn rings_is_read_by_rs_mp2_rpa_only_and_strictly_parsed() {
        for v in ["needed", "all"] {
            cfg(
                "rs-mp2-rpa",
                "energy",
                1,
                &format!("[mp2]\nrings = \"{v}\"\n"),
            )
            .validate_cli_wired_keys()
            .unwrap();
        }
        refused(
            &cfg("rs-mp2-rpa", "energy", 1, "[mp2]\nrings = \"some\"\n"),
            "expected \"needed\" or \"all\"",
        );
        refused(
            &cfg("att-rimp2", "energy", 1, "[mp2]\nrings = \"all\"\n"),
            "rs-mp2-rpa\" only",
        );
    }

    /// `[mp2] rpa_route` and its windows: parsed strictly, read by `drpa` without `[local]`.
    #[test]
    fn rpa_route_is_strict_and_belongs_to_the_full_rank_drpa() {
        use ferric_rpa::rpa_route::RpaRoute;
        let parsed = |kind: &str, mp2: &str, rest: &str| {
            let c = cfg(kind, "energy", 1, &format!("[mp2]\n{mp2}\n{rest}"));
            c.validate_cli_wired_keys()
                .and_then(|()| c.mp2.full_rank_rpa())
        };
        assert_eq!(parsed("drpa", "", "").unwrap().0, RpaRoute::LogDet);
        let (route, windows) = parsed(
            "drpa",
            "rpa_route = \"imaginary-time\"\nrpa_local_fit = [6.0, 9.0]\nrpa_propagator = [8.0, 10.0]",
            "",
        )
        .unwrap();
        assert_eq!(route, RpaRoute::ImaginaryTime);
        assert_eq!(windows.local_fit, Some((6.0, 9.0)));
        assert_eq!(windows.propagator, Some((8.0, 10.0)));
        let time = "rpa_route = \"imaginary-time\"\n";
        for (kind, mp2, rest, word) in [
            (
                "drpa",
                "rpa_route = \"time\"".to_string(),
                "",
                "unknown route",
            ),
            (
                "drpa",
                "rpa_local_fit = [6.0, 9.0]".into(),
                "",
                "imaginary-time",
            ),
            (
                "drpa",
                format!("{time}rpa_local_fit = [6.0]"),
                "",
                "two numbers",
            ),
            (
                "drpa",
                format!("{time}rpa_local_fit = [9.0, 6.0]"),
                "",
                "inner < outer",
            ),
            (
                "drpa",
                format!("{time}rpa_propagator = [8.0, 10.0]"),
                "",
                "needs the local-fit",
            ),
            (
                "drpa",
                time.into(),
                "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-5\n",
                "[local]",
            ),
        ] {
            let e = parsed(kind, &mp2, rest).unwrap_err();
            assert!(e.contains(word), "{mp2}: {e}");
        }
    }

    #[test]
    fn lr_propagator_refuses_the_truncation_of_the_dense_drpa() {
        let body = |trunc: &str| {
            let extra = format!(
                "[mp2]\nlr_aux_threshold = 1e-2\nlr_local_fit = [4.0, 7.0]\n\
                 lr_propagator = [8.0, 10.0]\n[rpa]\n{trunc}\n"
            );
            cfg("rs-mp2-rpa", "energy", 1, &extra)
        };
        refused(&body("trunc_thresh = 1e-4"), "trunc_thresh");
        refused(&body("trunc_thresh = 1e-4"), "lr_propagator");
        body("n_quad = 12").validate_cli_wired_keys().unwrap();
        body("trunc_thresh = 0.0")
            .validate_cli_wired_keys()
            .unwrap();
    }

    #[test]
    fn the_local_long_range_keys_need_the_small_set_and_each_other() {
        let run = |kind: &str, body: &str| {
            cfg(
                kind,
                "energy",
                1,
                &format!("[mp2]\nlr_aux_threshold = 1e-2\n{body}\n"),
            )
        };
        let all = "lr_local_fit = [4.0, 7.0]\nlr_propagator = [8.0, 10.0]";
        for body in ["lr_local_fit = [4.0, 7.0]", all] {
            run("rs-mp2-rpa", body).validate_cli_wired_keys().unwrap();
        }
        let fit = run("rs-mp2-rpa", all)
            .mp2
            .lr_local("rs-mp2-rpa")
            .unwrap()
            .unwrap();
        assert_eq!(
            (fit.outer, fit.response.unwrap().propagator),
            (7.0, (8.0, 10.0))
        );
        for (kind, body, want) in [
            ("drpa", "lr_local_fit = [4.0, 7.0]", "rs-mp2-rpa"),
            ("rs-mp2-rpa", "lr_local_fit = [4.0]", "two numbers"),
            ("rs-mp2-rpa", "lr_local_fit = [7.0, 4.0]", "lr_local_fit"),
            (
                "rs-mp2-rpa",
                "lr_propagator = [8.0, 10.0]",
                "needs lr_local_fit",
            ),
            (
                "rs-mp2-rpa",
                "lr_local_fit = [4.0, 7.0]\nlr_propagator = [10.0, 8.0]",
                "lr_propagator",
            ),
        ] {
            refused(&run(kind, body), want);
        }
        let no_set = cfg(
            "rs-mp2-rpa",
            "energy",
            1,
            "[mp2]\nlr_local_fit = [4.0, 7.0]\n",
        );
        refused(&no_set, "lr_aux_threshold");
    }

    #[test]
    fn lr_aux_threshold_is_read_by_lr_rings_only_and_must_be_usable() {
        let run = |kind: &str, body: &str| {
            let body = format!("[mp2]\nlr_aux_threshold = {body}\n");
            cfg(kind, "energy", 1, &body)
        };
        for body in [
            "1e-2",
            "1e-2\nformulation = \"lr-rings\"",
            "1e-2\nformulations = [\"lr-rings\"]",
            "1e-2\nattenuator = \"both\"\nomega_scan = [0.4]\nr0_sweep = [1.0]",
        ] {
            run("rs-mp2-rpa", body).validate_cli_wired_keys().unwrap();
        }
        for (kind, body, want) in [
            ("drpa", "1e-2", "lr_aux_threshold"),
            ("att-rimp2", "1e-2", "lr_aux_threshold"),
            (
                "rs-mp2-rpa",
                "1e-2\nformulation = \"mixed-rings\"",
                "belongs to formulation",
            ),
            (
                "rs-mp2-rpa",
                "1e-2\nformulations = [\"lr-rings\", \"mixed-rings\"]",
                "belongs to formulation",
            ),
            ("rs-mp2-rpa", "0.0", "between 0 and 1"),
            ("rs-mp2-rpa", "1.0", "between 0 and 1"),
            ("rs-mp2-rpa", "nan", "between 0 and 1"),
        ] {
            refused(&run(kind, body), want);
        }
    }

    /// The terfc att-rimp2 gradient runs closed and open shell: both
    /// gradient tasks pass the task check at multiplicity 1 and 3, with terfc
    /// and with the erfc operator.
    #[test]
    fn att_rimp2_gradient_tasks_admit_terfc_at_any_multiplicity() {
        for task in ["optimize", "frequencies"] {
            for mult in [1, 3] {
                cfg(
                    "att-rimp2",
                    task,
                    mult,
                    "[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.0\n",
                )
                .validate_task_compat()
                .unwrap_or_else(|e| panic!("{task}: terfc at multiplicity {mult} refused: {e}"));
            }
            for mult in [1, 3] {
                cfg("att-rimp2", task, mult, "[mp2]\nomega = 0.5\n")
                    .validate_task_compat()
                    .unwrap_or_else(|e| panic!("{task}: erfc refused: {e}"));
            }
        }
        cfg(
            "att-rimp2",
            "energy",
            1,
            "[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.0\n",
        )
        .validate_task_compat()
        .unwrap();
    }

    #[test]
    fn att_rimp2_operator_is_strict_and_keys_match_the_operator() {
        let op = |body: &str| cfg("att-rimp2", "energy", 1, body).mp2.att_rimp2_op();
        assert_eq!(op("").unwrap(), AttRimp2Op::Erfc);
        assert_eq!(
            op("[mp2]\natt_operator = \"ERFC\"\n").unwrap(),
            AttRimp2Op::Erfc
        );
        assert_eq!(
            op("[mp2]\natt_operator = \"terfc\"\n").unwrap(),
            AttRimp2Op::Terfc
        );
        assert_eq!(
            op("[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.2\n").unwrap(),
            AttRimp2Op::Terfc
        );
        for (body, needle) in [
            ("[mp2]\natt_operator = \"terf\"\n", "unknown value"),
            (
                "[mp2]\natt_r0 = 1.0\n",
                "not read by att-rimp2's default erfc",
            ),
            (
                "[mp2]\natt_operator = \"terfc\"\nomega = 0.4\n",
                "omega is not read",
            ),
            (
                "[mp2]\natt_operator = \"terfc\"\natt_r0 = 0.0\n",
                "finite and > 0",
            ),
            // The rs-mp2-rpa keys are refused with a pointer to the att_* ones.
            ("[mp2]\nattenuator = \"terfc\"\n", "use att_operator"),
            ("[mp2]\nr0 = 1.0\n", "use att_operator"),
            ("[mp2]\nr0_sweep = [1.0]\n", "use att_operator"),
        ] {
            let e = op(body).unwrap_err();
            assert!(e.contains(needle), "{body}: {e}");
            refused(&cfg("att-rimp2", "energy", 1, body), needle);
        }
    }

    #[test]
    fn terfc_r0_default_is_basis_aware_and_explicit_wins() {
        let bohr_per_ang = ferric_core::units::ANGSTROM_TO_BOHR;
        let c = cfg(
            "att-rimp2",
            "energy",
            1,
            "[mp2]\natt_operator = \"terfc\"\n",
        );
        let r0_ang = |basis: &str| {
            c.mp2
                .att_rimp2_operator(basis)
                .map(|o| o.distance / bohr_per_ang)
        };
        // aTZ uses 1.35, aDZ keeps 1.05; an alias hits the same row.
        assert!((r0_ang("aug-cc-pvtz").unwrap() - 1.35).abs() < 1e-12);
        assert!((r0_ang("AUG-CC-PVDZ").unwrap() - 1.05).abs() < 1e-12);
        assert!((r0_ang("6-31G(d)").unwrap() - 1.75).abs() < 1e-12);
        // Untabulated: hard error, never a silent 1.05.
        let e = r0_ang("sto-3g").unwrap_err();
        assert!(e.contains("set r0 explicitly"), "{e}");
        // Explicit r0 overrides the table, tabulated or not.
        let x = cfg(
            "att-rimp2",
            "energy",
            1,
            "[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.05\n",
        );
        let d = |b: &str| x.mp2.att_rimp2_operator(b).unwrap().distance / bohr_per_ang;
        assert!((d("aug-cc-pvtz") - 1.05).abs() < 1e-12);
        assert!((d("sto-3g") - 1.05).abs() < 1e-12);
    }

    /// The att-rimp2 operator of `body` in aug-cc-pVDZ (a tabulated basis).
    fn att_operator_in_adz(body: &str) -> Result<ferric_integrals::operator::Operator, String> {
        cfg("att-rimp2", "energy", 1, body)
            .mp2
            .att_rimp2_operator("aug-cc-pvdz")
    }

    #[test]
    fn att_omega_decouples_terfc_and_is_strict() {
        use ferric_integrals::operator::{Operator, OperatorKind};
        let bohr_per_ang = ferric_core::units::ANGSTROM_TO_BOHR;
        let op = att_operator_in_adz;
        // Linked default: byte-identical to Operator::terfc(r0).
        let linked = op("[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.0\n").unwrap();
        let want = Operator::terfc(bohr_per_ang);
        assert_eq!(linked.kind, OperatorKind::Terfc);
        assert_eq!(linked.omega, want.omega);
        assert_eq!(linked.distance, want.distance);
        // Decoupled: att_omega in Å⁻¹ reaches the operator in Bohr⁻¹.
        let sharp = op("[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.0\natt_omega = 4.0\n").unwrap();
        assert_eq!(sharp.distance, bohr_per_ang);
        assert!((sharp.omega - 4.0 / bohr_per_ang).abs() < 1e-12);
        assert!((sharp.omega * sharp.distance - 4.0).abs() < 1e-12);
        // erfc: omega Å⁻¹ -> Bohr⁻¹ (default 0.420).
        let e = op("").unwrap();
        assert_eq!(e.kind, OperatorKind::ErfcCoulomb);
        assert!((e.omega - 0.420 / bohr_per_ang).abs() < 1e-12);
        for (body, needle) in [
            (
                "[mp2]\natt_omega = 1.0\n",
                "not read by att-rimp2's default erfc",
            ),
            (
                "[mp2]\natt_operator = \"terfc\"\natt_omega = -1.0\n",
                "att_omega must be finite and > 0",
            ),
            (
                "[mp2]\natt_operator = \"terfc\"\natt_omega = 1.0\nomega = 0.4\n",
                "omega is not read",
            ),
        ] {
            let e = op(body).unwrap_err();
            assert!(e.contains(needle), "{body}: {e}");
        }
        refused(
            &cfg("rimp2", "energy", 1, "[mp2]\natt_omega = 1.0\n"),
            "\"att-rimp2\" only",
        );
    }

    #[test]
    fn ri_section_and_cdd_keys_are_strict() {
        let erfc = "[ri]\nmetric = \"erfc\"\nomega_bohr = 0.1\n";
        for kind in ["rimp2", "laplace-mp2", "laplace-sos-mp2", "pdep-rpa"] {
            let c = cfg(kind, "energy", 1, erfc);
            c.validate_cli_wired_keys().unwrap();
            assert!(!c.ri_fit().unwrap().is_coulomb());
        }
        // absent section: Coulomb, and no CDD route
        let c = cfg("laplace-mp2", "energy", 1, "");
        assert!(c.ri_fit().unwrap().is_coulomb() && !c.uses_cdd_route());
        assert!(cfg("laplace-mp2", "energy", 1, "[mp2]\ncdd_tol = 1e-6\n").uses_cdd_route());
        for (kind, task, mult, body, needle) in [
            ("ccsd", "energy", 1, erfc, "[ri] applies to"),
            ("rimp2", "optimize", 1, erfc, "energy-only"),
            ("rimp2", "energy", 3, erfc, "closed-shell"),
            ("laplace-mp2", "energy", 3, erfc, "closed-shell"),
            ("rimp2", "energy", 1, "[ri]\nmetric = \"erf\"\nomega_bohr = 0.1\n", "[ri]"),
            ("rimp2", "energy", 1, "[ri]\nmetric = \"erfc\"\n", "[ri]"),
            ("rimp2", "energy", 1, "[ri]\nomega_bohr = 0.1\n", "[ri]"),
            ("rimp2", "energy", 1, "[mp2]\ncdd_tol = 1e-6\n", "laplace-mp2"),
            ("laplace-mp2", "energy", 1, "[mp2]\ncdd_tol = -1.0\n", "finite and >= 0"),
            (
                "laplace-sos-mp2",
                "energy",
                1,
                "[mp2]\ncdd_pair_thresh = 1e-6\n",
                "SOS-MP2 does not have",
            ),
            (
                "laplace-sos-mp2",
                "energy",
                1,
                "[mp2]\ncdd_tol = 1e-6\nsos_formulation = \"ao\"\n",
                "sos_formulation",
            ),
            (
                "pdep-rpa",
                "energy",
                1,
                "[ri]\nmetric = \"erfc\"\nomega_bohr = 0.1\n[rpa]\nexport_npz = \"x.npz\"\n",
                "energy-only",
            ),
            (
                "rimp2",
                "energy",
                1,
                "[ri]\nmetric = \"erfc\"\nomega_bohr = 0.1\n[local]\nscheme = \"amplitude-threshold\"\neps = 1e-3\n",
                "[local]",
            ),
        ] {
            refused(&cfg(kind, task, mult, body), needle);
        }
        // a typo'd key in [ri] fails to parse at all (deny_unknown_fields)
        let bad = "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"sto-3g\"\n[method]\nkind = \"rimp2\"\n[ri]\nomega = 0.1\n";
        assert!(toml::from_str::<Config>(bad).is_err());
    }

    #[test]
    fn att_rimp2_local_is_wired_and_terfc_direct_takes_the_default_schwarz_skip() {
        let loc = "[local]\nscheme = \"amplitude-threshold\"\neps = 1e-3\nintegral_direct = true\n";
        // erfc + direct: the default Schwarz skip is fine (erfc has bounds).
        cfg(
            "att-rimp2",
            "energy",
            1,
            &format!("[mp2]\natt_operator = \"erfc\"\nomega = 1.0\n{loc}"),
        )
        .validate_local()
        .unwrap();
        // terfc + direct takes the same default Schwarz skip, and schwarz_skip
        // = 0.0 stays available as the explicit opt-out.
        for extra in ["", "schwarz_skip = 0.0\n"] {
            cfg(
                "att-rimp2",
                "energy",
                1,
                &format!(
                    "[mp2]\natt_operator = \"terfc\"\natt_r0 = 1.05\natt_omega = 4.0\n{loc}{extra}"
                ),
            )
            .validate_local()
            .unwrap();
        }
        // [mp2] keys the local path does not read are still hard errors.
        refused(
            &cfg(
                "att-rimp2",
                "energy",
                1,
                &format!("[mp2]\nc_os = 1.0\n{loc}schwarz_skip = 0.0\n"),
            ),
            "not read by the local",
        );
    }

    #[test]
    fn att_keys_are_refused_off_att_rimp2() {
        refused(
            &cfg(
                "rs-mp2-rpa",
                "energy",
                1,
                "[mp2]\nattenuator = \"terf\"\natt_operator = \"terfc\"\n",
            ),
            "attenuator = \"erf\" | \"terf\"",
        );
        refused(
            &cfg("rimp2", "energy", 1, "[mp2]\natt_r0 = 1.0\n"),
            "\"att-rimp2\" only",
        );
        // rs-mp2-rpa's own keys are untouched.
        cfg(
            "rs-mp2-rpa",
            "energy",
            1,
            "[mp2]\nattenuator = \"terf\"\nr0 = 1.2\n",
        )
        .validate_cli_wired_keys()
        .unwrap();
    }

    // ---- [mp2] reference ----

    #[test]
    fn mp2_reference_is_strict_and_open_shell_rimp2_energy_only() {
        let rohf = "[mp2]\nreference = \"ROHF\"\n";
        let c = cfg("rimp2", "energy", 2, rohf);
        c.validate_cli_wired_keys().unwrap();
        assert_eq!(c.mp2.parse_reference().unwrap(), OpenShellReference::Rohf);
        assert_eq!(
            cfg("rimp2", "energy", 2, "").mp2.parse_reference().unwrap(),
            OpenShellReference::Uhf
        );
        refused(
            &cfg("rimp2", "energy", 2, "[mp2]\nreference = \"rks\"\n"),
            "[mp2] reference: unknown value",
        );
        refused(&cfg("rimp2", "energy", 1, rohf), "open-shell molecule");
        for (kind, task) in [
            ("rimp2", "optimize"),
            ("rimp2", "frequencies"),
            ("scs-mp2", "energy"),
            ("oo-rimp2", "energy"),
        ] {
            refused(&cfg(kind, task, 2, rohf), "[mp2] reference is read by");
        }
    }

    // ---- [gw] reference ----

    #[test]
    fn gw_reference_is_strict_open_shell_and_gw_only() {
        let c = cfg("gw", "energy", 2, "[gw]\nreference = \"ROHF\"\n");
        c.validate_cli_wired_keys().unwrap();
        assert_eq!(c.gw.parse_reference().unwrap(), OpenShellReference::Rohf);
        assert_eq!(
            cfg("gw", "energy", 2, "").gw.parse_reference().unwrap(),
            OpenShellReference::Uhf
        );
        refused(
            &cfg("gw", "energy", 2, "[gw]\nreference = \"rks\"\n"),
            "unknown value",
        );
        refused(
            &cfg("gw", "energy", 1, "[gw]\nreference = \"rohf\"\n"),
            "open-shell molecule",
        );
        refused(
            &cfg("pdep-rpa", "energy", 2, "[gw]\nreference = \"rohf\"\n"),
            "\"gw\" only",
        );
    }
}

#[cfg(test)]
mod rpa_gradient_default_tests {
    use super::*;
    use ferric_rpa::gradient::RpaGradientMethod;

    fn rpa(gradient: Option<&str>, trunc: Option<f64>) -> RpaCfg {
        RpaCfg {
            gradient: gradient.map(str::to_string),
            trunc_thresh: trunc,
            ..RpaCfg::default()
        }
    }

    /// An unset `[rpa] gradient` is not parsed to a method (it resolves in
    /// `RpaGradientMethod::resolve_default`), and the unset `trunc_thresh` is 0
    /// whatever the gradient method.
    #[test]
    fn unset_gradient_resolves_late_and_every_method_is_full_rank() {
        let trunc = |c: &RpaCfg| {
            c.pdep_config(c.rpa_quadrature().unwrap(), 0, None)
                .unwrap()
                .trunc_thresh
        };
        let c = rpa(None, None);
        let req = c.requested_gradient().unwrap();
        assert_eq!(req, None);
        assert_eq!(trunc(&c), 0.0);

        let c = rpa(Some("analytic"), None);
        let req = c.requested_gradient().unwrap();
        assert_eq!(req, Some(RpaGradientMethod::Analytic));
        assert_eq!(trunc(&c), 0.0);

        let c = rpa(Some("fd"), None);
        let req = c.requested_gradient().unwrap();
        assert!(matches!(
            req,
            Some(RpaGradientMethod::FiniteDifference { .. })
        ));
        assert_eq!(trunc(&c), 0.0);

        let c = rpa(None, Some(1e-3));
        assert_eq!(trunc(&c), 1e-3);
        assert!(rpa(Some("numeric"), None).requested_gradient().is_err());
    }

    /// `[scf] rsh_sr_ace` round-trips through the TOML parse and the
    /// load-time validation: an integer refresh interval of at least 2.
    #[test]
    fn rsh_sr_ace_parses_and_validates() {
        let cfg = |kind: &str, task: &str, extra: &str| {
            toml::from_str::<Config>(&format!(
                "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\
                 [basis]\nname = \"sto-3g\"\n\
                 [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n{extra}"
            ))
            .expect("test config must parse")
        };
        let ok = cfg("ksdft", "energy", "[scf]\nrsh_sr_ace = 3\n");
        assert_eq!(ok.scf.rsh_sr_ace, Some(3));
        ok.scf.validate().expect("k = 3 is valid");
        assert_eq!(cfg("ksdft", "energy", "").scf.rsh_sr_ace, None);
        for bad in [0, 1] {
            let c = cfg("ksdft", "energy", &format!("[scf]\nrsh_sr_ace = {bad}\n"));
            let e = c.scf.validate().expect_err("below 2 must be refused");
            assert!(e.contains("rsh_sr_ace"), "{e}");
        }
        let src = "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\
                   [basis]\nname = \"sto-3g\"\n[method]\nkind = \"ksdft\"\n\
                   [scf]\nrsh_sr_ace = \"3\"\n";
        assert!(
            toml::from_str::<Config>(src).is_err(),
            "a string is not an interval"
        );
    }
}
