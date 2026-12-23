//! What a long geometry run leaves on disk, so that a killed run, or a power
//! cut, loses at most one step (or steps that took under a second together).
//!
//! Three pieces, all opt-in from the library's side (a library caller that
//! sets nothing gets exactly the old behaviour and no files):
//!
//! * **Per-step record and last geometry** (`GeomRestart::last_geometry`,
//!   `SaddleConfig::last_geometry`, `IrcConfig::last_geometry`). Every point a
//!   geometry driver evaluates is a `geom_step` record of the JSON run log
//!   ([`crate::runlog`]; a no-op when no log is installed) carrying the
//!   driver, the step, the energy, the max and RMS gradient, the length of
//!   the step that reached it, whether it was accepted and the coordinates
//!   (Bohr). When a path is set, every accepted point is also written there
//!   as an XYZ file (Angstrom), atomically and synced, so a killed run or a
//!   power cut always leaves a complete, usable geometry. Points that come
//!   within a second of the last write wait for the next one, or for the end
//!   of the search, which always writes ([`LastGeometry`]). The CLI sets that path on every
//!   `task = "optimize"` run.
//! * **Optimizer resume file** (`GeomRestart::resume`): the complete BFGS
//!   state after every step, atomically. A later run with the same identity
//!   continues from it; see `OptState` for what is stored.
//! * **Finite-difference Hessian rows**
//!   ([`crate::frequencies::FrequencyConfig::fd_resume`]): each displaced
//!   gradient of the `6N` stencil, appended as one checksummed line once it
//!   is computed. A later run with the same identity reuses every stored row
//!   and computes only the missing ones.
//!
//! # Identity
//!
//! A resume file is used only for the calculation that wrote it. The caller
//! supplies the identity of the surface (`ResumeSpec::identity`: in the CLI
//! the [`ScfIdentity`](crate::checkpoint::ScfIdentity) fields of the starting
//! (or reference) geometry plus the input's sections, in Python the same plus
//! the keyword arguments), and the build (`ResumeSpec::build`). The driver
//! adds what it owns: the atoms, the starting coordinates (bitwise, as a hash
//! of their bit patterns), and the settings that decide the step sequence
//! (trust radius, coordinates, initial Hessian, trust rule, SCF warm start) or
//! the rows (displacement `delta`, coordinate count). Any difference, and any
//! build that is not the writing one (version, commit and dirty flag equal),
//! is an error naming the fields: a mismatched file is never used and never
//! overwritten. The convergence thresholds and `max_steps` are not part of
//! the identity (they decide only when to stop), so a run that ran out of
//! steps can be continued with a larger budget.
//!
//! # Integrity
//!
//! Floats are stored as their 64-bit patterns (hex), so a restored state is
//! bit for bit the written one. The optimizer file carries an FNV-1a checksum
//! over its body and is replaced atomically (same-directory temp file,
//! `sync_all`, rename, directory fsync on Unix). The Hessian rows are an
//! append-only JSON Lines file whose header and every row carry their own
//! checksum and are fsynced as written. A trailing line with no newline is
//! what a kill during an append leaves: it is dropped (with a note) and that
//! row is recomputed. Any complete line that does not parse or fails its
//! checksum is corruption, not a kill, and is an error.

mod atomic;
mod fd;
mod opt;

pub(crate) use atomic::write_atomic;
pub(crate) use fd::FdRows;
pub(crate) use opt::{OptPersist, OptState, SearchSpace};

use crate::checkpoint::{BuildStamp, CheckpointError, FieldClass, IdentityField, Mismatch};
use ferric_core::mol::Molecule;
use ferric_core::units::BOHR_TO_ANGSTROM;
use ferric_core::FerricError;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// A resume file the caller asked for, and what it must match.
#[derive(Debug, Clone, PartialEq)]
pub struct ResumeSpec {
    /// The file. Missing: the run starts fresh and creates it. Present: it is
    /// read, checked against the identity and continued; a mismatch is an
    /// error.
    pub path: PathBuf,
    /// The caller's identity fields (method, basis, settings); the driver
    /// adds its own (see the module docs). Compared by name, exactly.
    pub identity: Vec<IdentityField>,
    /// The running build. A file from any other build is refused.
    pub build: BuildStamp,
}

/// What an optimization leaves on disk ([`crate::optimize::OptimizeConfig::restart`]).
/// The default writes nothing.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GeomRestart {
    /// Keep the last accepted geometry here as XYZ (Angstrom), replaced
    /// atomically and synced, at most once a second and always at the end. A
    /// failed write warns once and the run goes on.
    pub last_geometry: Option<PathBuf>,
    /// Keep the optimizer state in this resume file and continue from it.
    pub resume: Option<ResumeSpec>,
}

/// The XYZ text of `mol` (Angstrom, 12 decimals), with `comment` on line 2.
#[must_use]
pub fn xyz_text(mol: &Molecule, comment: &str) -> String {
    let mut s = format!("{}\n{}\n", mol.atoms.len(), comment.replace('\n', " "));
    for a in &mol.atoms {
        s.push_str(&format!(
            "{:<3} {:18.12} {:18.12} {:18.12}\n",
            a.symbol,
            a.x * BOHR_TO_ANGSTROM,
            a.y * BOHR_TO_ANGSTROM,
            a.zpos * BOHR_TO_ANGSTROM,
        ));
    }
    s
}

/// Warn about a failed last-geometry write once per process: a full disk
/// must not print one warning per step, and must not fail the calculation
/// (the resume file, which the user asked for, is the one that errors).
static LAST_GEOMETRY_WARNED: AtomicBool = AtomicBool::new(false);

/// Least time from the end of one last-geometry write to the start of the
/// next: a write syncs the file and its directory, which takes longer than a
/// step of a small molecule.
const LAST_GEOMETRY_EVERY: Duration = Duration::from_secs(1);

/// The last-geometry file of one search. Each write replaces it by a synced
/// temp file, so it is complete at every moment, also after a power cut. A
/// point that comes too soon after a write is kept, and written when the
/// search ends (on drop, so also when it ends in an error) unless a later
/// point replaced it.
pub(crate) struct LastGeometry {
    path: Option<PathBuf>,
    every: Duration,
    written: Cell<Option<Instant>>,
    waiting: RefCell<Option<String>>,
}

impl LastGeometry {
    /// `None` writes nothing.
    pub(crate) fn new(path: Option<PathBuf>) -> Self {
        Self {
            path,
            every: LAST_GEOMETRY_EVERY,
            written: Cell::new(None),
            waiting: RefCell::new(None),
        }
    }

    /// `mol` is the last geometry now.
    fn set(&self, mol: &Molecule, comment: &str) {
        let Some(path) = &self.path else {
            return;
        };
        let text = xyz_text(mol, comment);
        if self.written.get().is_some_and(|t| t.elapsed() < self.every) {
            *self.waiting.borrow_mut() = Some(text);
            return;
        }
        *self.waiting.borrow_mut() = None;
        write_last_geometry(path, &text);
        self.written.set(Some(Instant::now()));
    }
}

impl Drop for LastGeometry {
    fn drop(&mut self) {
        if let (Some(path), Some(text)) = (&self.path, self.waiting.get_mut().take()) {
            write_last_geometry(path, &text);
        }
    }
}

/// Atomically write `text` to `path`. Never fails the run.
fn write_last_geometry(path: &Path, text: &str) {
    if let Err(e) = write_atomic(path, text.as_bytes()) {
        if !LAST_GEOMETRY_WARNED.swap(true, Ordering::SeqCst) {
            eprintln!(
                "[warning] could not write the last geometry to {}: {e}; the run \
                 continues, further failures are not reported",
                path.display()
            );
        }
    }
}

/// `mol` with its flat Cartesian coordinates (Bohr) replaced by `x`.
pub(crate) fn molecule_at(template: &Molecule, x: &[f64]) -> Molecule {
    let mut m = template.clone();
    for (a, &[x, y, z]) in m.atoms.iter_mut().zip(x.as_chunks::<3>().0) {
        (a.x, a.y, a.zpos) = (x, y, z);
    }
    m
}

/// Flat Cartesian coordinates (Bohr), atom-major.
pub(crate) fn flat_coords(mol: &Molecule) -> Vec<f64> {
    mol.atoms.iter().flat_map(|a| [a.x, a.y, a.zpos]).collect()
}

/// Max and RMS absolute component of a gradient.
pub(crate) fn grad_norms(g: &[f64]) -> (f64, f64) {
    let g_max = g.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let g_rms = if g.is_empty() {
        0.0
    } else {
        (g.iter().map(|v| v * v).sum::<f64>() / g.len() as f64).sqrt()
    };
    (g_max, g_rms)
}

/// One point of a geometry loop as the run log records it: `step_norm` is
/// the length of the step that reached it (0 for the first point).
#[derive(Clone, Copy)]
pub(crate) struct GeomPoint<'a> {
    pub(crate) step: usize,
    pub(crate) energy: f64,
    pub(crate) gradient: &'a [f64],
    pub(crate) step_norm: f64,
    pub(crate) accepted: bool,
}

/// One `geom_step` record of the run log (no-op without a log). `driver`
/// names the loop (`optimize`, `saddle`, `irc-forward`, `irc-reverse`);
/// `x` the coordinates (Bohr for a molecule).
pub(crate) fn step_record(driver: &str, point: GeomPoint<'_>, x: &[f64]) {
    use crate::runlog::json_f64;
    let GeomPoint {
        step,
        energy,
        gradient,
        step_norm,
        accepted,
    } = point;
    let Some(rl) = crate::runlog::log() else {
        return;
    };
    let (g_max, g_rms) = grad_norms(gradient);
    rl.note(
        "geom_step",
        serde_json::json!({
            "driver": driver,
            "step": step,
            "energy": json_f64(energy),
            "g_max": json_f64(g_max),
            "g_rms": json_f64(g_rms),
            "step_norm": json_f64(step_norm),
            "accepted": accepted,
            "coords_bohr": x.iter().copied().map(json_f64).collect::<Vec<_>>(),
        }),
    );
}

/// [`step_record`] plus, for an accepted point, the last-geometry file.
pub(crate) fn record_point(
    driver: &str,
    last_geometry: &LastGeometry,
    mol: &Molecule,
    point: GeomPoint<'_>,
) {
    let x = flat_coords(mol);
    step_record(driver, point, &x);
    if point.accepted {
        let (step, energy) = (point.step, point.energy);
        let comment = format!("{driver} step {step} E = {energy:.12} Hartree (ferric)");
        last_geometry.set(mol, &comment);
    }
}

// ---- identity -------------------------------------------------------------

/// 64-bit FNV-1a, the checksum the SCF checkpoint uses.
pub(crate) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(crate) fn bits(v: f64) -> String {
    format!("{:016x}", v.to_bits())
}

pub(crate) fn bits_vec(v: &[f64]) -> Vec<String> {
    v.iter().copied().map(bits).collect()
}

pub(crate) fn unbits(s: &str, what: &str) -> Result<f64, CheckpointError> {
    if s.len() != 16 {
        return Err(CheckpointError::Format(format!(
            "{what}: {s:?} is not a 16-digit hex bit pattern"
        )));
    }
    u64::from_str_radix(s, 16)
        .map(f64::from_bits)
        .map_err(|e| CheckpointError::Format(format!("{what}: {s:?}: {e}")))
}

pub(crate) fn unbits_vec(v: &[String], what: &str) -> Result<Vec<f64>, CheckpointError> {
    v.iter().map(|s| unbits(s, what)).collect()
}

pub(crate) fn field(name: &str, class: FieldClass, value: String) -> IdentityField {
    IdentityField {
        name: name.to_string(),
        class,
        value,
    }
}

/// The atoms and the coordinates (bitwise, hashed) of `mol`.
pub(crate) fn molecule_fields(mol: &Molecule, coords_name: &str) -> Vec<IdentityField> {
    let symbols: Vec<&str> = mol.atoms.iter().map(|a| a.symbol.as_str()).collect();
    let x = flat_coords(mol);
    let raw: Vec<u8> = x.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    vec![
        field("atoms", FieldClass::Structure, symbols.join(" ")),
        field(
            "charge_multiplicity",
            FieldClass::Structure,
            format!("{} {}", mol.charge, mol.multiplicity),
        ),
        field(
            coords_name,
            FieldClass::Coordinates,
            format!("fnv1a:{:016x} n={}", fnv1a(&raw), x.len()),
        ),
    ]
}

/// Every field of `file` and `current` that differs, by name.
fn diff_fields(file: &[IdentityField], current: &[IdentityField]) -> Vec<Mismatch> {
    // A name may repeat (one field per entry of a list); compare the values
    // under each name in order, so a change in any copy is seen.
    fn group(fields: &[IdentityField]) -> BTreeMap<&str, Vec<&IdentityField>> {
        let mut m: BTreeMap<&str, Vec<&IdentityField>> = BTreeMap::new();
        for f in fields {
            m.entry(f.name.as_str()).or_default().push(f);
        }
        m
    }
    let (a, b) = (group(file), group(current));
    let mut names: Vec<&str> = a.keys().chain(b.keys()).copied().collect();
    names.sort_unstable();
    names.dedup();
    let mut out = Vec::new();
    for name in names {
        let (fa, fb) = (a.get(name), b.get(name));
        let n = fa.map_or(0, Vec::len).max(fb.map_or(0, Vec::len));
        for k in 0..n {
            let (ea, eb) = (fa.and_then(|v| v.get(k)), fb.and_then(|v| v.get(k)));
            let (va, vb) = (ea.map(|f| f.value.clone()), eb.map(|f| f.value.clone()));
            if va != vb {
                out.push(Mismatch {
                    name: name.to_string(),
                    class: eb.or(ea).map_or(FieldClass::Structure, |f| f.class),
                    file: va,
                    current: vb,
                });
            }
        }
    }
    out
}

/// Refuse a file whose identity or build is not this run's.
pub(crate) fn check_identity(
    file_identity: &[IdentityField],
    file_build: &BuildStamp,
    current_identity: &[IdentityField],
    current_build: &BuildStamp,
) -> Result<(), CheckpointError> {
    let mismatches = diff_fields(file_identity, current_identity);
    if !mismatches.is_empty() {
        return Err(CheckpointError::Identity(mismatches));
    }
    if file_build != current_build {
        return Err(CheckpointError::OtherBuild {
            file: file_build.to_string(),
            current: current_build.to_string(),
        });
    }
    Ok(())
}

/// A [`CheckpointError`] about the resume file at `path`, as a run error that
/// says how to start over.
pub(crate) fn resume_error(path: &Path, what: &str, e: &CheckpointError) -> FerricError {
    FerricError::General(format!(
        "{what} {}: {e}. The file was not used and is left as it is; move or \
         delete it to start this calculation from the beginning, or turn resume off",
        path.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A point soon after a write waits, a later one replaces it, and the end
    /// of the search writes the last one. Without a least time every point is
    /// written at once.
    #[test]
    fn close_points_wait_and_the_end_writes_the_last() {
        let dir = std::env::temp_dir().join(format!("ferric-last-geom-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.opt.xyz");
        let mol = Molecule::parse_xyz("1\n\nHe 0 0 0\n", 0, 1).unwrap();
        let on_disk = || {
            let text = std::fs::read_to_string(&path).unwrap();
            text.lines().nth(1).unwrap().to_string()
        };
        let mut hour = LastGeometry::new(Some(path.clone()));
        hour.every = Duration::from_secs(3600);
        for k in 0..4 {
            hour.set(&mol, &format!("step {k}"));
            assert_eq!(on_disk(), "step 0");
        }
        drop(hour);
        assert_eq!(on_disk(), "step 3");
        let mut always = LastGeometry::new(Some(path.clone()));
        always.every = Duration::ZERO;
        for k in 4..7 {
            always.set(&mol, &format!("step {k}"));
            assert_eq!(on_disk(), format!("step {k}"));
        }
        std::fs::remove_file(&path).unwrap();
        // Nothing waits, so the end does not write again.
        drop(always);
        assert!(!path.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
