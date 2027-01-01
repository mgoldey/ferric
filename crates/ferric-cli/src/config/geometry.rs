//! `[optimize]`, `[md]` and `[frequencies]`.

use super::environment::ferric_msg;
use super::Config;
use crate::methods;
use serde::Deserialize;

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
    /// other periodic route is an error ([`periodic_warm_start`](super::periodic::periodic_warm_start)).
    pub scf_warm_start: Option<bool>,
    /// Periodic (`[cell]`) optimization only: `"fixed"` (the default: atoms move
    /// at a fixed lattice), `"full"` (lattice shape and volume relax with the
    /// atoms, driven by the analytic stress) or `"isotropic"` (volume only,
    /// shape fixed). Strict: `periodic::resolve_cell_relax`.
    pub cell: Option<String>,
    /// External pressure `P` in GPa of a variable-cell optimization (default
    /// 0): the optimizer minimizes the enthalpy `E + P Omega`. Needs
    /// `cell = "full" | "isotropic"`.
    pub pressure: Option<f64>,
    /// Stress convergence threshold in GPa of a variable-cell optimization:
    /// `max |sigma + P I|` must fall below it, besides the energy and gradient
    /// thresholds (default [`DEFAULT_STRESS_THRESH_GPA`](super::periodic::DEFAULT_STRESS_THRESH_GPA)). Needs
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
