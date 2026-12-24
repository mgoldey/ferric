//! `[scf] save_reference` / `read_reference` / `reference_file` (and the same keywords on the
//! Python correlated drivers, `Surface::Python`): the reference SCF of a
//! correlated kind, written once it converges and read back in place of the
//! solve by a later run (RI-MP2 now, CCSD on the same reference next).
//!
//! The file is a `ferric_scf::checkpoint` final file. A read is a
//! [`ReadMode::Skip`]: every identity field must match, coordinates bitwise,
//! the file must be `Converged` and at least as tight as this run asks, and it
//! must come from this build unless `read_reference_other_build` is set. A
//! mismatch is an error, never a fresh SCF in its place: a run that names a
//! file and quietly solves anyway would hide a wrong path.
//!
//! `reference_file` is the restartable form ([`ReferenceKeys::action`]): a
//! file at the path is read exactly as `read_reference` reads it (a mismatch is
//! the same error, and the file is never overwritten); no file means solve and
//! save, as `save_reference` does. A job killed in its correlated stage then
//! resumes without re-solving the SCF.
//!
//! The identity is the library's ([`ScfIdentity::new`] on the configuration
//! the reference is solved with) plus what decides the reference in the CLI
//! and is not in `RhfConfig`: the route that converges it
//! ([`ReferencePlan::route`]: plain `solve_rhf`, the DF-guess or
//! DF-increments two-stage SCF and its aux, the UHF driver, GW's UHF/ROHF)
//! and the MPI rank count.
//!
//! The Python bindings call the same functions (`save_reference=` /
//! `read_reference=` on `run_rimp2`, `run_ccsd`, `run_ccsd_t`) with their own
//! route names, so a Python file is never read as a CLI one or the reverse;
//! [`Surface`] picks how a message names the keys.

use crate::error::CliError;
use ferric_scf::checkpoint::{
    BuildStamp, Checkpoint, CheckpointError, FieldClass, IdentityField, ReadMode, ReadVerdict,
    ScfIdentity,
};
use ferric_scf::result::{ScfResult, Spin};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::PreparedSystem;
use std::path::Path;

/// Who names the keys: the CLI's `[scf]` table or a Python keyword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface {
    /// `[scf] save_reference = "..."`.
    Cli,
    /// `save_reference="..."` on a Python entry point.
    Python,
}

impl Surface {
    /// The key as the user wrote it, for a message.
    fn key(self, name: &str) -> String {
        match self {
            Surface::Cli => format!("[scf] {name}"),
            Surface::Python => name.to_string(),
        }
    }

    /// The setting that turns `name` on, for a hint.
    fn set_true(self, name: &str) -> String {
        match self {
            Surface::Cli => format!("set [scf] {name} = true"),
            Surface::Python => format!("pass {name}=True"),
        }
    }
}

/// `reference_file`: the one key that both saves and reuses a reference.
pub const REUSE_KEY: &str = "reference_file";

/// The reference-file keys a run names (`[scf]` keys or Python keywords):
/// `save_reference` (solve, then save), `read_reference` (read, never solve),
/// `reference_file` (read when the file exists, else solve and save), and
/// `read_reference_other_build`. At most one path key.
#[derive(Clone, Debug, Default)]
pub struct ReferenceKeys {
    pub save: Option<String>,
    pub read: Option<String>,
    pub reuse: Option<String>,
    pub other_build: bool,
}

/// What a run does with its reference file, decided before the SCF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReferenceAction {
    /// Solve the reference, then write it to `path`.
    Save { path: String, key: &'static str },
    /// Read the reference from `path` in place of the solve.
    Read { path: String, key: &'static str },
}

impl ReferenceAction {
    /// The key that named the file, for messages.
    pub fn key(&self) -> &'static str {
        match *self {
            Self::Save { key, .. } | Self::Read { key, .. } => key,
        }
    }
}

impl ReferenceKeys {
    /// Whether any path key is set.
    pub fn any(&self) -> bool {
        self.save.is_some() || self.read.is_some() || self.reuse.is_some()
    }

    /// The path key that is set, for messages (`None` when none is).
    pub fn key(&self) -> Option<&'static str> {
        [
            (self.read.is_some(), "read_reference"),
            (self.save.is_some(), "save_reference"),
            (self.reuse.is_some(), REUSE_KEY),
        ]
        .into_iter()
        .find_map(|(set, k)| set.then_some(k))
    }

    /// Whether this run may read a file (and so skip the SCF's own stability
    /// analysis, which the file does not store).
    pub fn may_read(&self) -> bool {
        self.read.is_some() || self.reuse.is_some()
    }

    /// The combinations that cannot work, refused before any integral: two
    /// path keys, `read_reference_other_build` with nothing to read, an
    /// empty path. Messages name the keys as `surface` spells them.
    pub fn validate(&self, surface: Surface) -> Result<(), String> {
        let k = |name: &str| surface.key(name);
        let set: Vec<&str> = [
            (self.save.is_some(), "save_reference"),
            (self.read.is_some(), "read_reference"),
            (self.reuse.is_some(), REUSE_KEY),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect();
        if let [a, b, ..] = set[..] {
            let why = if self.reuse.is_some() {
                "reference_file alone already reads the file when it exists and saves it when \
                 it does not"
            } else {
                "a read reference is already on disk"
            };
            return Err(format!("{} and {} cannot both be set: {why}", k(a), k(b)));
        }
        if self.other_build && !self.may_read() {
            return Err(format!(
                "{} is read only with {} or {}; it would be silently ignored",
                k("read_reference_other_build"),
                k("read_reference"),
                k(REUSE_KEY)
            ));
        }
        for (name, path) in [
            ("save_reference", &self.save),
            ("read_reference", &self.read),
            (REUSE_KEY, &self.reuse),
        ] {
            if path.as_deref().is_some_and(|p| p.trim().is_empty()) {
                return Err(format!(
                    "{} must be a file path, got an empty string",
                    k(name)
                ));
            }
        }
        Ok(())
    }

    /// What this run does: `reference_file` reads a file that exists (any
    /// entry at the path, so a dangling link or a directory is refused by the
    /// read rather than overwritten) and saves otherwise. `None` when no path
    /// key is set.
    pub fn action(&self) -> Option<ReferenceAction> {
        if let Some(path) = &self.read {
            return Some(ReferenceAction::Read {
                path: path.clone(),
                key: "read_reference",
            });
        }
        if let Some(path) = &self.save {
            return Some(ReferenceAction::Save {
                path: path.clone(),
                key: "save_reference",
            });
        }
        let path = self.reuse.clone()?;
        Some(if std::fs::symlink_metadata(&path).is_ok() {
            ReferenceAction::Read {
                path,
                key: REUSE_KEY,
            }
        } else {
            ReferenceAction::Save {
                path,
                key: REUSE_KEY,
            }
        })
    }
}

/// How this run would solve its reference: the spin treatment, the
/// configuration the solver receives, and the route that converges it.
pub struct ReferencePlan<'a> {
    /// The reference's spin treatment.
    pub spin: Spin,
    /// The configuration handed to the solver.
    pub config: &'a RhfConfig,
    /// Which driver converges it, with what the driver reads besides
    /// `config` (the DF-guess aux, for example). Compared as text.
    pub route: String,
    /// How messages name the keys.
    pub surface: Surface,
}

/// Identity field names the CLI adds to the library's.
const ROUTE_FIELD: &str = "cli_reference_route";
const RANKS_FIELD: &str = "mpi_ranks";

/// The identity of the reference this run would solve.
pub fn identity(sys: &PreparedSystem, plan: &ReferencePlan<'_>) -> Result<ScfIdentity, CliError> {
    let mut id = ScfIdentity::new(
        sys.mol(),
        sys.basis_set(),
        plan.spin,
        &sys.op(),
        plan.config,
    )
    .map_err(|e| CliError::msg(format!("{}: {e}", plan.surface.key("reference identity"))))?;
    for (name, value) in [
        (ROUTE_FIELD, plan.route.clone()),
        (RANKS_FIELD, sys.ctx().size.to_string()),
    ] {
        id.fields.push(IdentityField {
            name: name.to_string(),
            class: FieldClass::Route,
            value,
        });
    }
    Ok(id)
}

/// The running build, as the checkpoint compares builds.
fn build_stamp() -> BuildStamp {
    BuildStamp {
        version: ferric_build_info::VERSION.to_string(),
        commit: ferric_build_info::commit_known().then(|| ferric_build_info::COMMIT.to_string()),
        dirty: ferric_build_info::DIRTY,
    }
}

/// `(Tr[D h], Vnn)` with `h = T + V` from this run's integrals: stored on
/// save and recomputed on read. A cheap consistency check that the file's
/// density fits this basis and geometry, on top of the identity (which
/// already compares both).
fn energy_pieces(sys: &PreparedSystem, density_total: &ndarray::Array2<f64>) -> (f64, f64) {
    let h = ferric_integrals::oneelectron::hcore(sys.basis());
    let e1 = (density_total * &h).sum();
    (e1, sys.mol().nuclear_repulsion())
}

/// Before the SCF: a `save_reference` (or new `reference_file`) path must name a file in a directory
/// that exists, not a directory or a symlink (the atomic write refuses a
/// symlink only after the SCF), so a typo costs nothing rather than the whole
/// SCF.
pub fn check_save_path(surface: Surface, key: &str, path: &str) -> Result<(), CliError> {
    let key = surface.key(key);
    let fail = |why: String| CliError::msg(format!("{key} {path:?}: {why}"));
    let p = Path::new(path);
    if let Ok(meta) = std::fs::symlink_metadata(p) {
        if meta.file_type().is_symlink() {
            return Err(fail("is a symlink; name the file itself".to_string()));
        }
        if meta.is_dir() {
            return Err(fail("is a directory; name a file in it".to_string()));
        }
    }
    let parent = p.parent().filter(|d| !d.as_os_str().is_empty());
    if let Some(dir) = parent {
        if !dir.is_dir() {
            return Err(fail(format!("directory {} does not exist", dir.display())));
        }
    }
    Ok(())
}

/// Before the SCF: refuse a reference the file cannot store, so a
/// `save_reference` never writes a file every read refuses and a
/// `read_reference` never pretends to replace such an SCF. Both are
/// properties of the solve itself: the COSX final-grid pass (its energy is
/// not the stored Fock's) and polarizable embedding (its induced dipoles are
/// not stored).
pub fn refuse_unstorable(
    surface: Surface,
    key: &str,
    config: &RhfConfig,
    k_builder: Option<ferric_scf::options::KBuilderKind>,
) -> Result<(), CliError> {
    let key = surface.key(key);
    if k_builder == Some(ferric_scf::options::KBuilderKind::Cosx)
        && config.cosx.final_grid.is_some()
    {
        let instead = match surface {
            Surface::Cli => "Set [scf] cosx_final_pass = false, or use another exchange route",
            Surface::Python => "Use another k_builder",
        };
        return Err(CliError::msg(format!(
            "{key} cannot be used with the COSX final-grid pass (on by default with \
             COSX exchange): the reference's energy comes from a one-shot pass on another \
             grid that the file does not store. {instead}"
        )));
    }
    if config.polarizable.is_some() {
        return Err(CliError::msg(format!(
            "{key} cannot be used with polarizable embedding ([qmmm] \
             polarizabilities_angstrom3): the converged induced dipoles are not stored"
        )));
    }
    Ok(())
}

/// Write the converged reference under the key `key` (`save_reference`, or
/// `reference_file` on a run that found no file). A reference that did not converge is not
/// written (no read could use it), with a warning; the run goes on. Under MPI
/// only the root rank writes. `config` is the one the solver received: the
/// in-core ERI route it recorded is stored with the file.
pub fn save(
    path: &str,
    key: &str,
    sys: &PreparedSystem,
    mut identity: ScfIdentity,
    plan: &ReferencePlan<'_>,
    result: &ScfResult,
) -> Result<(), CliError> {
    identity.density_conv = ferric_scf::density_target::met_by(result, plan.config);
    let reuse = key == REUSE_KEY;
    let (key, config) = (plan.surface.key(key), plan.config);
    if !sys.ctx().is_root() {
        return Ok(());
    }
    // `reference_file` never replaces a file: one that appeared while this
    // run solved (another run of the same input) is left as it is.
    if reuse && std::fs::symlink_metadata(path).is_ok() {
        eprintln!(
            "warning: {key} {path:?} not written: the file appeared while this run solved \
             its reference (another run?), and reference_file never replaces a file"
        );
        return Ok(());
    }
    if !result.converged {
        eprintln!(
            "warning: {key} {path:?} not written: the reference SCF did not \
             converge (exit {:?}), and a read accepts only a converged reference",
            result.exit
        );
        return Ok(());
    }
    let (e1, vnn) = energy_pieces(sys, &result.density_total);
    let checksum = Checkpoint::from_result(result, e1, vnn, identity, build_stamp())
        .and_then(|mut ck| {
            if let Some(state) = ck.final_state.as_mut() {
                state.eri_route = config.eri_route.get();
                state.run_choices = ferric_core::memory::choices::snapshot();
            }
            ck.write(Path::new(path))
        })
        .map_err(|e| CliError::msg(format!("{key} {path:?}: {e}")))?;
    eprintln!("[ferric] SCF reference saved to {path} (checksum {checksum:016x})");
    if let Some(rl) = ferric_scf::runlog::log() {
        rl.note(
            "scf_reference_saved",
            serde_json::json!({ "path": path, "checksum": format!("{checksum:016x}") }),
        );
    }
    Ok(())
}

/// A reference read from a file, and what the run log and certificate record
/// about it.
pub struct ReadReference {
    pub result: ScfResult,
    /// The run log's `scf_reference` entry of the `run_end` record.
    pub record: serde_json::Value,
    /// The certificate route `reference`: which file, which checksum.
    pub provenance: String,
}

/// Check `ck` against the reference this run asks for, and say whether the SCF
/// has to go on from it. A file saved at a looser `density_conv` than the
/// default of a correlated reference (an earlier build's default was 1e-6) is
/// not refused: it is accepted at its own threshold, and the SCF continues.
fn check_identity(
    ck: &Checkpoint,
    current: &ScfIdentity,
    allow_other_build: bool,
) -> Result<(ReadVerdict, bool), CheckpointError> {
    let default_conv = ferric_scf::options::CORRELATED_REFERENCE_DENSITY_CONV;
    let mode = || ReadMode::Skip { allow_other_build };
    match ck.check(current, &build_stamp(), mode()) {
        Err(CheckpointError::Looser {
            field,
            file,
            requested,
        }) if field == "density_conv" && requested == default_conv => {
            let at_file = ScfIdentity {
                density_conv: file,
                ..current.clone()
            };
            Ok((ck.check(&at_file, &build_stamp(), mode())?, true))
        }
        checked => Ok((checked?, false)),
    }
}

/// What to do about a file refused with `e`, appended to the message.
fn refusal_hint(e: &CheckpointError, reuse: bool, surface: Surface) -> String {
    match e {
        CheckpointError::Identity(_) if reuse => {
            "; this run would solve a different reference. The file is never \
             overwritten and the SCF is not re-solved in its place: move or delete it \
             to solve and save this one, or name another reference_file"
                .to_string()
        }
        CheckpointError::Identity(_) => {
            "; this run would solve a different reference, so remove read_reference \
             to solve it, or save one with these settings"
                .to_string()
        }
        CheckpointError::OtherBuild { .. } => format!(
            "; {} to accept it",
            surface.set_true("read_reference_other_build")
        ),
        _ => String::new(),
    }
}

/// Read `path` in place of the SCF this run would solve under `plan`.
pub fn read(
    path: &str,
    key: &str,
    sys: &PreparedSystem,
    current: &ScfIdentity,
    plan: &ReferencePlan<'_>,
    allow_other_build: bool,
) -> Result<ReadReference, CliError> {
    let surface = plan.surface;
    let reuse = key == REUSE_KEY;
    let key = surface.key(key);
    let fail = |e: String| CliError::msg(format!("{key} {path:?}: {e}"));
    let st = ferric_core::timing::Stage::start("reference read: file + checksum + identity");
    let ck = Checkpoint::read(Path::new(path)).map_err(|e| fail(e.to_string()))?;
    let (verdict, continues) = check_identity(&ck, current, allow_other_build)
        .map_err(|e| fail(format!("{e}{}", refusal_hint(&e, reuse, surface))))?;
    st.end();
    let state = ck
        .final_state
        .as_ref()
        .ok_or_else(|| fail("not a final file".to_string()))?;
    let (stored_e1, stored_vnn) = (state.one_electron_energy, state.nuclear_repulsion);
    let writer_threads = state.writer_threads;
    let (file_energy_conv, file_density_conv) = (ck.identity.energy_conv, ck.identity.density_conv);
    // Consumed: the arrays move into the result.
    let result = ck
        .into_result(plan.config)
        .map_err(|e| fail(e.to_string()))?;
    let st = ferric_core::timing::Stage::start("reference read: Tr[D h] check (hcore)");
    let (e1, vnn) = energy_pieces(sys, &result.density_total);
    st.end();
    if e1.to_bits() != stored_e1.to_bits() || vnn.to_bits() != stored_vnn.to_bits() {
        return Err(fail(format!(
            "the stored density does not reproduce its one-electron energy on this run's \
             integrals (Tr[Dh] {e1:e} vs stored {stored_e1:e}, Vnn {vnn:e} vs stored \
             {stored_vnn:e})"
        )));
    }
    let checksum = verdict.file_hash.map(|h| format!("{h:016x}"));
    let checksum_text = checksum.as_deref().unwrap_or("none");
    let file_iterations = result.iterations;
    let after = if continues {
        format!(
            "converged to density_conv {file_density_conv:e}, and the SCF continues from it to \
             this run's {:e}",
            current.density_conv
        )
    } else {
        "no SCF iterations run".to_string()
    };
    eprintln!(
        "[ferric] SCF reference read from {path} (checksum {checksum_text}, {file_iterations} \
         iterations when it was solved, exit {:?}); {after}",
        result.exit,
    );
    let result = if continues {
        ferric_scf::warm_start::continue_scf(sys, plan.config, &result)
            .map_err(|e| fail(e.to_string()))?
    } else {
        result
    };
    if file_energy_conv < current.energy_conv || file_density_conv < current.density_conv {
        eprintln!(
            "[ferric] the reference was converged tighter than this run asks (energy_conv \
             {file_energy_conv:e}, density_conv {file_density_conv:e}); the results are those \
             of that reference, not of a fresh SCF at this run's thresholds"
        );
    }
    if verdict.build_override_used {
        eprintln!(
            "warning: {key}: the file was written by build {}, this is {}; \
             accepted on read_reference_other_build",
            verdict.file_build,
            build_stamp()
        );
    }
    let record = serde_json::json!({
        "read": path,
        "checksum": checksum,
        "file_iterations": file_iterations,
        "continued_iterations": continues.then_some(result.iterations),
        "file_energy_conv": file_energy_conv,
        "file_density_conv": file_density_conv,
        "file_threads": writer_threads,
        "file_build": verdict.file_build.to_string(),
        "build_override_used": verdict.build_override_used,
    });
    let how = if continues { "continued" } else { "read" };
    let provenance = format!("{how} from {path} (checksum {checksum_text})");
    Ok(ReadReference {
        result,
        record,
        provenance,
    })
}
