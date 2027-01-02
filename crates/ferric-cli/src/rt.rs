//! `method.kind = "rt-tddft"`: real-time Hartree-Fock or Kohn-Sham propagation
//! of the converged closed-shell reference through `ferric_rt::run_rt`, the
//! code the Python `run_rt_tddft` runs.

use crate::config::Config;
use crate::error::CliError;
use crate::methods::PostScf;
use ferric_core::basis::BasisSet;
use ferric_core::parallel::ParallelContext;
use ferric_rt::{
    check_spectrum_settings, default_damping, rt_certificate, run_rt, run_rt_with_cubes,
    spectrum_peaks, uniform_omegas, DensityCubes, ExternalField, Pulse, PulseSettings, RtConfig,
    RtResult, RtSystem, SpectrumPoint, DEFAULT_N_OMEGA, DEFAULT_OMEGA_MAX,
};
use ferric_scf::PreparedSystem;
use serde::Deserialize;
use std::fmt::Write as _;

/// Kind name.
const KIND: &str = "rt-tddft";

/// `[rt]`: atomic units throughout.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct RtCfg {
    /// Time step. Default 0.05.
    pub dt: Option<f64>,
    /// Number of steps. Default 1000.
    pub n_steps: Option<usize>,
    /// `"kick"` (default), `"cw"`, `"gaussian"` or `"off"`.
    pub field: Option<String>,
    /// Polarization. Default `[0, 0, 1]`.
    pub direction: Option<[f64; 3]>,
    /// Kick only; default 1e-3.
    pub strength: Option<f64>,
    /// `cw` and `gaussian`.
    pub amplitude: Option<f64>,
    /// `cw` and `gaussian`.
    pub omega: Option<f64>,
    /// `gaussian`.
    pub center: Option<f64>,
    /// `gaussian`.
    pub width: Option<f64>,
    /// `cw` and `gaussian`; default 0.
    pub phase: Option<f64>,
    /// Convergence of the midpoint Fock matrix. Default 1e-9.
    pub midpoint_tol: Option<f64>,
    /// Fock builds allowed per step. Default 50.
    pub midpoint_max_iter: Option<usize>,
    /// Kick only: damping of the spectrum. Default 4 / (dt n_steps).
    pub damping: Option<f64>,
    /// Kick only: largest frequency of the spectrum. Default 2.
    pub omega_max: Option<f64>,
    /// Kick only: number of frequencies. Default 2001.
    pub n_omega: Option<usize>,
    /// Write time, field, dipole, energy and electron count to this file.
    pub csv: Option<String>,
    /// Kick only: write frequency, polarizability and strength to this file.
    pub spectrum_csv: Option<String>,
    /// Write the electron density as `<prefix>_density_<step>.cube`.
    pub density_cubes: Option<String>,
    /// Steps between two density cubes. Default 20.
    pub density_every: Option<usize>,
    /// Grid step of the density cubes (Bohr). Default 0.3.
    pub cube_spacing: Option<f64>,
    /// Grid margin around the atoms (Bohr). Default 4.
    pub cube_margin: Option<f64>,
}

impl RtCfg {
    /// The library settings.
    fn config(&self) -> Result<RtConfig, String> {
        let settings = PulseSettings {
            strength: self.strength,
            amplitude: self.amplitude,
            omega: self.omega,
            center: self.center,
            width: self.width,
            phase: self.phase,
        };
        let pulse = Pulse::from_settings(self.field.as_deref().unwrap_or("kick"), settings)
            .map_err(|e| format!("[rt] {e}"))?;
        let field = ExternalField::new(pulse, self.direction.unwrap_or([0.0, 0.0, 1.0]))
            .map_err(|e| format!("[rt] {e}"))?;
        let d = RtConfig::default();
        let config = RtConfig {
            dt: self.dt.unwrap_or(d.dt),
            n_steps: self.n_steps.unwrap_or(d.n_steps),
            field,
            midpoint_tol: self.midpoint_tol.unwrap_or(d.midpoint_tol),
            midpoint_max_iter: self.midpoint_max_iter.unwrap_or(d.midpoint_max_iter),
        };
        if !(config.dt.is_finite() && config.dt > 0.0) {
            return Err(format!("[rt] dt must be positive, got {}", config.dt));
        }
        if config.n_steps == 0 {
            return Err("[rt] n_steps must be at least 1".into());
        }
        if let Pulse::Kick { strength } = pulse {
            self.check_kick_spectrum(strength, config.dt * config.n_steps as f64)?;
        } else {
            let kick_only = [
                ("damping", self.damping.is_some()),
                ("omega_max", self.omega_max.is_some()),
                ("n_omega", self.n_omega.is_some()),
                ("spectrum_csv", self.spectrum_csv.is_some()),
            ];
            if let Some((key, _)) = kick_only.iter().find(|(_, set)| *set) {
                return Err(format!(
                    "[rt] {key} belongs to the spectrum of a delta kick (field = \"kick\")"
                ));
            }
        }
        Ok(config)
    }

    /// The density cubes asked for, if any.
    fn cubes(&self) -> Result<Option<DensityCubes>, String> {
        let Some(prefix) = &self.density_cubes else {
            let needs = [
                ("density_every", self.density_every.is_some()),
                ("cube_spacing", self.cube_spacing.is_some()),
                ("cube_margin", self.cube_margin.is_some()),
            ];
            return match needs.iter().find(|(_, set)| *set) {
                Some((key, _)) => Err(format!("[rt] {key} needs density_cubes")),
                None => Ok(None),
            };
        };
        let mut cubes = DensityCubes::new(prefix);
        cubes.every = self.density_every.unwrap_or(cubes.every);
        cubes.spacing = self.cube_spacing.unwrap_or(cubes.spacing);
        cubes.margin = self.cube_margin.unwrap_or(cubes.margin);
        Ok(Some(cubes))
    }

    /// The spectrum settings of a kick run, before the SCF: a requested
    /// spectrum needs a kick of nonzero strength, and the grid and damping
    /// are those of [`check_spectrum_settings`].
    fn check_kick_spectrum(&self, strength: f64, total_time: f64) -> Result<(), String> {
        if strength == 0.0 && self.spectrum_csv.is_some() {
            return Err("[rt] spectrum_csv needs a kick of nonzero strength".into());
        }
        check_spectrum_settings(
            self.damping.unwrap_or_else(|| default_damping(total_time)),
            self.omega_max.unwrap_or(DEFAULT_OMEGA_MAX),
            self.n_omega.unwrap_or(DEFAULT_N_OMEGA),
        )
        .map_err(|e| format!("[rt] {e}"))
    }
}

/// `[rt]` with another kind is an error.
pub(crate) fn check_section(cfg: &Config) -> Result<(), String> {
    if cfg.rt.is_some() && cfg.method.kind != KIND {
        return Err(format!(
            "[rt] is read by method.kind = \"{KIND}\" only (got \"{}\")",
            cfg.method.kind
        ));
    }
    Ok(())
}

/// What the propagation would refuse, before the reference SCF runs.
pub(crate) fn refuse_before_scf(
    cfg: &Config,
    sys: &PreparedSystem,
    _bs: &BasisSet,
    _budget: Option<usize>,
) -> Result<(), CliError> {
    let rt = cfg.rt.clone().unwrap_or_default();
    rt.config().map_err(CliError::msg)?;
    if let Some(cubes) = rt.cubes().map_err(CliError::msg)? {
        cubes
            .check(sys.mol())
            .map_err(|e| CliError::msg(e.to_string()))?;
    }
    if cfg.molecule.multiplicity != 1 {
        return Err(CliError::msg(
            "method.kind = \"rt-tddft\" is closed-shell only (multiplicity 1)",
        ));
    }
    if cfg.dft.dispersion.is_some() {
        return Err(CliError::msg(
            "[dft] dispersion is not read by method.kind = \"rt-tddft\": the nuclei are fixed",
        ));
    }
    if let Some(name) = cfg.dft.functional.as_deref() {
        ferric_rt::check_functional(name).map_err(|e| CliError::msg(e.to_string()))?;
    }
    Ok(())
}

/// Propagate the converged reference and report.
pub(crate) fn run_rt_arm(run: PostScf<'_>) -> Result<(), CliError> {
    let cfg = run.cfg.rt.clone().unwrap_or_default();
    let rt = cfg.config().map_err(CliError::msg)?;
    let ctx = ParallelContext::new();
    let (mol, prep, bounds) = (run.sys.mol(), run.sys.basis(), run.sys.bounds());
    let (scf_config, scf) = (run.rhf_config, run.result);
    let r = match cfg.cubes().map_err(CliError::msg)? {
        Some(cubes) => run_rt_with_cubes(
            &RtSystem {
                ctx: &ctx,
                mol,
                prep,
                bounds,
                config: scf_config,
                scf,
            },
            &rt,
            &cubes,
            run.bs,
        ),
        None => run_rt(&ctx, mol, prep, bounds, scf_config, scf, &rt),
    }
    .map_err(|e| CliError::msg(format!("rt-tddft failed: {e}")))?;

    println!(
        "Real-time {} propagation: {} steps of {} au ({:.3} fs), field {:?} along {:?}",
        run.rhf_config.xc.as_deref().unwrap_or("Hartree-Fock"),
        rt.n_steps,
        rt.dt,
        rt.dt * rt.n_steps as f64 * 0.024_188_843,
        rt.field.pulse,
        rt.field.direction()
    );
    print_series(&r);
    let drift = r
        .electrons
        .iter()
        .fold(0.0_f64, |m, n| m.max((n - r.electrons[0]).abs()));
    let idempotency = r.idempotency_error.iter().fold(0.0_f64, |m, &x| m.max(x));
    println!(
        "  {} Fock builds; largest electron-count change {drift:.1e}, idempotency error \
         {idempotency:.1e}",
        r.midpoint_builds
    );

    if let (Some((_, first)), Some((_, last))) = (r.density_cubes.first(), r.density_cubes.last()) {
        println!(
            "  {} density cubes: {first} to {last}",
            r.density_cubes.len()
        );
    }

    let spectrum = if let Pulse::Kick { strength } = rt.field.pulse {
        if strength == 0.0 {
            None
        } else {
            let damping = cfg
                .damping
                .unwrap_or_else(|| default_damping(rt.dt * rt.n_steps as f64));
            let omegas = uniform_omegas(
                cfg.omega_max.unwrap_or(DEFAULT_OMEGA_MAX),
                cfg.n_omega.unwrap_or(DEFAULT_N_OMEGA),
            );
            let points = r
                .spectrum(damping, &omegas)
                .map_err(|e| CliError::msg(e.to_string()))?;
            println!(
                "  Absorption along the kick (damping {damping:.4} Hartree); maxima above 5% \
                 of the largest:"
            );
            let peaks = spectrum_peaks(&points, 0.05);
            if let Some(p) = peaks
                .iter()
                .max_by(|a, b| a.strength.total_cmp(&b.strength))
            {
                println!("  strongest line = {:.4} Hartree", p.omega);
            }
            println!("  {:>12}  {:>10}  {:>12}", "omega (Ha)", "eV", "S(omega)");
            for p in &peaks {
                println!(
                    "  {:>12.4}  {:>10.3}  {:>12.4}",
                    p.omega,
                    p.omega * 27.211_386_245_988,
                    p.strength
                );
            }
            Some(points)
        }
    } else {
        None
    };

    if let Some(path) = cfg.csv.as_deref() {
        write(path, &series_csv(&r))?;
    }
    if let Some((path, points)) = cfg.spectrum_csv.as_deref().zip(spectrum.as_deref()) {
        write(path, &spectrum_csv(points))?;
    }
    let certificate = crate::print_certificate(&rt_certificate(run.cert, &rt));
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.result(
            "rt-tddft",
            run.result.energy,
            serde_json::json!({
                "energy_is": "scf_reference_only",
                "dt": rt.dt,
                "n_steps": rt.n_steps,
                "time": r.times,
                "dipole": r.dipole,
                "electronic_energy": r.energy,
                "midpoint_builds": r.midpoint_builds,
                "certificate": certificate,
            }),
        );
    }
    Ok(())
}

/// At most 21 samples, the first and the last among them.
fn print_series(r: &RtResult) {
    println!(
        "  {:>9}  {:>12}  {:>12}  {:>12}  {:>18}",
        "t (au)", "mu_x", "mu_y", "mu_z", "energy (Ha)"
    );
    let last = r.times.len() - 1;
    let every = last.div_ceil(20).max(1);
    for k in (0..=last).filter(|k| k % every == 0 || *k == last) {
        let [x, y, z] = r.dipole[k];
        println!(
            "  {:>9.3}  {x:>12.6}  {y:>12.6}  {z:>12.6}  {:>18.10}",
            r.times[k], r.energy[k]
        );
    }
}

fn series_csv(r: &RtResult) -> String {
    let mut out = String::from("time,field_x,field_y,field_z,mu_x,mu_y,mu_z,energy,electrons\n");
    for k in 0..r.times.len() {
        let (e, mu) = (r.field[k], r.dipole[k]);
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{},{},{}",
            r.times[k], e[0], e[1], e[2], mu[0], mu[1], mu[2], r.energy[k], r.electrons[k]
        );
    }
    out
}

fn spectrum_csv(points: &[SpectrumPoint]) -> String {
    let mut out = String::from("omega,alpha_re,alpha_im,strength\n");
    for p in points {
        let _ = writeln!(
            out,
            "{},{},{},{}",
            p.omega, p.polarizability.re, p.polarizability.im, p.strength
        );
    }
    out
}

fn write(path: &str, text: &str) -> Result<(), CliError> {
    std::fs::write(path, text).map_err(|e| CliError::msg(format!("[rt] cannot write {path}: {e}")))
}
