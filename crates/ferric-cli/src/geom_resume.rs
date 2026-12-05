//! What a long geometry task leaves on disk (`ferric_scf::geom_restart`):
//! the last geometry of every `task = "optimize"` run, and the opt-in resume
//! files `[optimize] resume` and `[frequencies] resume`.
//!
//! ```toml
//! [optimize]
//! resume = true                 # <input stem>.opt-resume.json beside the input
//! # resume = "runs/water.json"  # or a path
//!
//! [frequencies]
//! resume = true                 # <input stem>.freq-resume.jsonl beside the input
//! ```
//!
//! With `resume` set, a missing file means "start, and write it as you go";
//! an existing one is continued, and one written for anything else (another
//! method, basis, setting, starting geometry or build) is an error that names
//! what differs. Nothing is silently restarted and no file is overwritten.
//!
//! The identity is the library's [`ScfIdentity`] of the starting (reference)
//! geometry plus every section of the input file, canonicalized (key order,
//! comments and spacing do not matter; values do), except what only decides
//! when to stop or where output goes: `[optimize] max_steps`, `g_max_thresh`,
//! `g_rms_thresh`, `e_conv`, the `resume` keys, the thermochemistry and IR
//! keys of `[frequencies]`, and the `[output]`, `[memory]` and `[parallel]`
//! sections. The other task's section is left out too.

use crate::config::Config;
use crate::error::CliError;
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_scf::checkpoint::{BuildStamp, FieldClass, IdentityField, ScfIdentity};
use ferric_scf::geom_restart::{GeomRestart, ResumeSpec};
use ferric_scf::rhf::RhfConfig;
use serde::Deserialize;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// `resume = true | false | "path"`.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(untagged)]
pub enum ResumeKey {
    /// `true`: the default path beside the input; `false`: off.
    Enabled(bool),
    /// An explicit file.
    Path(String),
}

/// Suffix of the default `[optimize] resume` file.
pub const OPT_RESUME_EXT: &str = "opt-resume.json";
/// Suffix of the default `[frequencies] resume` file.
pub const FREQ_RESUME_EXT: &str = "freq-resume.jsonl";
/// Suffix of the last-geometry file every optimization writes.
pub const LAST_GEOMETRY_EXT: &str = "opt.xyz";

/// The file `key` names for the input at `toml_path`, or `None` when off.
#[must_use]
pub fn resolve(key: Option<&ResumeKey>, toml_path: &Path, ext: &str) -> Option<PathBuf> {
    match key? {
        ResumeKey::Enabled(false) => None,
        ResumeKey::Enabled(true) => Some(toml_path.with_extension(ext)),
        ResumeKey::Path(p) => Some(PathBuf::from(p)),
    }
}

fn is_on(key: Option<&ResumeKey>) -> bool {
    matches!(key, Some(ResumeKey::Enabled(true) | ResumeKey::Path(_)))
}

/// Load-time checks: each `resume` key belongs to its task, names a file,
/// and the frequency one has a finite-difference Hessian to resume.
pub(crate) fn validate(cfg: &Config) -> Result<(), String> {
    let task = cfg.method.task.as_str();
    for (section, key, owner) in [
        ("optimize", cfg.optimize.resume.as_ref(), "optimize"),
        (
            "frequencies",
            cfg.frequencies.resume.as_ref(),
            "frequencies",
        ),
    ] {
        if let Some(ResumeKey::Path(p)) = key {
            if p.trim().is_empty() {
                return Err(format!(
                    "[{section}] resume = \"\" names no file; use true for the default \
                     path or give a file name"
                ));
            }
        }
        if !is_on(key) {
            continue;
        }
        if task != owner {
            return Err(format!(
                "[{section}] resume is read by method.task = \"{owner}\" only; task = \
                 \"{task}\" would silently ignore it"
            ));
        }
        if cfg.cell.is_some() {
            return Err(format!(
                "[{section}] resume is not implemented for periodic systems ([cell]); \
                 remove the key"
            ));
        }
    }
    if is_on(cfg.frequencies.resume.as_ref()) {
        if let Some(h) = cfg.frequencies.hessian.as_deref() {
            let analytic =
                ferric_scf::frequencies::HessianMethod::parse_config_str(h).is_ok_and(|m| {
                    matches!(
                        m,
                        ferric_scf::frequencies::HessianMethod::Analytic
                            | ferric_scf::frequencies::HessianMethod::AnalyticMovingGrid
                    )
                });
            if analytic {
                return Err(format!(
                    "[frequencies] resume keeps the rows of a finite-difference Hessian; \
                     hessian = \"{h}\" is one SCF with nothing to resume. Remove resume or \
                     use hessian = \"auto\" / \"fd\""
                ));
            }
        }
    }
    Ok(())
}

/// The running build, as the checkpoint compares builds.
#[must_use]
pub fn build_stamp() -> BuildStamp {
    BuildStamp {
        version: ferric_build_info::VERSION.to_string(),
        commit: ferric_build_info::commit_known().then(|| ferric_build_info::COMMIT.to_string()),
        dirty: ferric_build_info::DIRTY,
    }
}

/// Canonical text of a TOML value: tables with sorted keys, floats as bit
/// patterns, so formatting and key order do not matter but values do.
fn canonical(v: &toml::Value, out: &mut String) {
    match v {
        toml::Value::String(s) => {
            let _ = write!(out, "{s:?}");
        }
        toml::Value::Integer(i) => {
            let _ = write!(out, "{i}");
        }
        toml::Value::Float(f) => {
            let _ = write!(out, "f{:016x}", f.to_bits());
        }
        toml::Value::Boolean(b) => {
            let _ = write!(out, "{b}");
        }
        toml::Value::Datetime(d) => {
            let _ = write!(out, "d{d}");
        }
        toml::Value::Array(a) => {
            out.push('[');
            for (k, x) in a.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                canonical(x, out);
            }
            out.push(']');
        }
        toml::Value::Table(t) => {
            let mut keys: Vec<&String> = t.keys().collect();
            keys.sort();
            out.push('{');
            for (k, key) in keys.into_iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{key:?}=");
                canonical(&t[key], out);
            }
            out.push('}');
        }
    }
}

/// Sections never in the identity, and keys dropped from the ones that are.
const SKIPPED_SECTIONS: &[&str] = &["output", "memory", "parallel"];
const SKIPPED_KEYS: &[(&str, &str)] = &[
    ("optimize", "max_steps"),
    ("optimize", "g_max_thresh"),
    ("optimize", "g_rms_thresh"),
    ("optimize", "e_conv"),
    ("optimize", "resume"),
    ("frequencies", "resume"),
    ("frequencies", "temperature"),
    ("frequencies", "pressure"),
    ("frequencies", "symmetry_number"),
    ("frequencies", "ir_intensities"),
];

/// One identity field per section of the input file (`input[<section>]`),
/// leaving out `other_sections` and what the module docs list.
fn input_fields(toml_path: &Path, other_sections: &[&str]) -> Result<Vec<IdentityField>, CliError> {
    let text = std::fs::read_to_string(toml_path).map_err(|e| {
        CliError::msg(format!(
            "resume identity: cannot read {}: {e}",
            toml_path.display()
        ))
    })?;
    let raw: toml::Value = toml::from_str(&text)
        .map_err(|e| CliError::msg(format!("resume identity: {}: {e}", toml_path.display())))?;
    let Some(table) = raw.as_table() else {
        return Ok(Vec::new());
    };
    let mut names: Vec<&String> = table.keys().collect();
    names.sort();
    let mut out = Vec::new();
    for name in names {
        if SKIPPED_SECTIONS.contains(&name.as_str()) || other_sections.contains(&name.as_str()) {
            continue;
        }
        let mut value = table[name].clone();
        if let Some(t) = value.as_table_mut() {
            for (section, key) in SKIPPED_KEYS {
                if section == name {
                    t.remove(*key);
                }
            }
        }
        let mut text = String::new();
        canonical(&value, &mut text);
        out.push(IdentityField {
            name: format!("input[{name}]"),
            class: FieldClass::Method,
            value: text,
        });
    }
    Ok(out)
}

/// The SCF identity of `mol` plus the input's sections.
#[allow(clippy::too_many_arguments)]
fn identity(
    toml_path: &Path,
    other_sections: &[&str],
    method: &str,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
) -> Result<Vec<IdentityField>, CliError> {
    let spin = match method {
        "uhf" => ferric_scf::Spin::Unrestricted,
        "rohf" => ferric_scf::Spin::RestrictedOpen,
        _ if mol.multiplicity > 1 => ferric_scf::Spin::Unrestricted,
        _ => ferric_scf::Spin::Restricted,
    };
    let scf = ScfIdentity::new(mol, bs, spin, &op, rhf_config)
        .map_err(|e| CliError::msg(format!("resume identity: {e}")))?;
    let mut fields = scf.fields;
    fields.extend(input_fields(toml_path, other_sections)?);
    Ok(fields)
}

/// The resume file of a Python geometry call (`resume="path"` on
/// `run_optimize` / `run_frequencies`): the [`ScfIdentity`] of `mol` plus
/// `call`, the canonical text of the call's other keyword arguments.
pub fn python_resume_spec(
    path: &str,
    mol: &Molecule,
    bs: &BasisSet,
    spin: ferric_scf::Spin,
    rhf_config: &RhfConfig,
    call: String,
) -> Result<ResumeSpec, CliError> {
    if path.trim().is_empty() {
        return Err(CliError::msg(
            "resume=\"\" names no file; pass a file path".to_string(),
        ));
    }
    let scf = ScfIdentity::new(mol, bs, spin, &Operator::coulomb(), rhf_config)
        .map_err(|e| CliError::msg(format!("resume identity: {e}")))?;
    let mut identity = scf.fields;
    // ScfIdentity keeps the convergence thresholds outside `fields`.
    identity.push(IdentityField {
        name: "scf.energy_conv,density_conv".to_string(),
        class: FieldClass::Method,
        value: format!(
            "{:016x},{:016x}",
            scf.energy_conv.to_bits(),
            scf.density_conv.to_bits()
        ),
    });
    identity.push(IdentityField {
        name: "python_call".to_string(),
        class: FieldClass::Method,
        value: call,
    });
    Ok(ResumeSpec {
        path: PathBuf::from(path),
        identity,
        build: build_stamp(),
    })
}

fn refuse_mpi(ctx: &ParallelContext, section: &str) -> Result<(), CliError> {
    if ctx.size > 1 {
        return Err(CliError::msg(format!(
            "[{section}] resume is not supported under MPI ({} ranks): every rank would \
             have to restore the same state. Run it on one rank, or remove resume",
            ctx.size
        )));
    }
    Ok(())
}

/// `OptimizeConfig::restart` for this run: the last geometry beside the input
/// (`<stem>.opt.xyz`, root rank only) and the resume file if asked for.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_restart(
    cfg: &Config,
    toml_path: &Path,
    ctx: &ParallelContext,
    method: &str,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
) -> Result<GeomRestart, CliError> {
    let last_geometry = ferric_core::parallel::writes_artifacts()
        .then(|| toml_path.with_extension(LAST_GEOMETRY_EXT));
    if let Some(p) = &last_geometry {
        println!("Last geometry after every step: {}", p.display());
    }
    let resume = match resolve(cfg.optimize.resume.as_ref(), toml_path, OPT_RESUME_EXT) {
        None => None,
        Some(path) => {
            refuse_mpi(ctx, "optimize")?;
            Some(ResumeSpec {
                path,
                identity: identity(
                    toml_path,
                    &["frequencies", "md"],
                    method,
                    mol,
                    bs,
                    op,
                    rhf_config,
                )?,
                build: build_stamp(),
            })
        }
    };
    Ok(GeomRestart {
        last_geometry,
        resume,
    })
}

/// `FrequencyConfig::fd_resume` for this run, if `[frequencies] resume` asks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn frequencies_resume(
    cfg: &Config,
    toml_path: &Path,
    ctx: &ParallelContext,
    method: &str,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
) -> Result<Option<ResumeSpec>, CliError> {
    let Some(path) = resolve(cfg.frequencies.resume.as_ref(), toml_path, FREQ_RESUME_EXT) else {
        return Ok(None);
    };
    refuse_mpi(ctx, "frequencies")?;
    Ok(Some(ResumeSpec {
        path,
        identity: identity(
            toml_path,
            &["optimize", "md"],
            method,
            mol,
            bs,
            op,
            rhf_config,
        )?,
        build: build_stamp(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(text: &str) -> Vec<IdentityField> {
        let dir = std::env::temp_dir().join(format!("ferric-geomresume-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("t{}.toml", fnv(text)));
        std::fs::write(&p, text).unwrap();
        let out = input_fields(&p, &["frequencies"]).unwrap();
        let _ = std::fs::remove_file(&p);
        out
    }

    fn fnv(s: &str) -> u64 {
        s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        })
    }

    #[test]
    fn formatting_and_stop_keys_do_not_change_the_identity_but_values_do() {
        let a = fields("[method]\nkind = \"rhf\"\ntask = \"optimize\"\n[optimize]\ntrust_radius = 0.1\nmax_steps = 5\n");
        let b = fields("# note\n[optimize]\nmax_steps = 50\nresume = true\ntrust_radius = 0.10\n[method]\ntask = \"optimize\"\nkind = \"rhf\"\n[output]\njson = false\n[frequencies]\ndelta = 0.01\n");
        assert_eq!(a, b);
        let c = fields(
            "[method]\nkind = \"rhf\"\ntask = \"optimize\"\n[optimize]\ntrust_radius = 0.2\n",
        );
        assert_ne!(a, c);
    }

    #[test]
    fn resume_keys_resolve_strictly() {
        let p = Path::new("/x/water.toml");
        assert_eq!(resolve(None, p, OPT_RESUME_EXT), None);
        assert_eq!(
            resolve(Some(&ResumeKey::Enabled(false)), p, OPT_RESUME_EXT),
            None
        );
        assert_eq!(
            resolve(Some(&ResumeKey::Enabled(true)), p, OPT_RESUME_EXT),
            Some(PathBuf::from("/x/water.opt-resume.json"))
        );
        assert_eq!(
            resolve(Some(&ResumeKey::Path("r.json".into())), p, OPT_RESUME_EXT),
            Some(PathBuf::from("r.json"))
        );
    }
}
