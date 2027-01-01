//! `[gpu]`, `[precision]`, `[memory]` and `[parallel]`: what a run may use of the
//! machine.

use serde::Deserialize;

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
