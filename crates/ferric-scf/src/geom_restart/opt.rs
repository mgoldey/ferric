//! The optimizer resume file and the per-step bookkeeping of the BFGS loops.

use super::{
    bits, bits_vec, check_identity, field, fnv1a, molecule_at, molecule_fields, record_point,
    resume_error, step_record, unbits, unbits_vec, write_atomic, GeomPoint, ResumeSpec,
};
use crate::checkpoint::{BuildStamp, CheckpointError, FieldClass, IdentityField};
use crate::optimize::OptimizeConfig;
use crate::result::Spin;
use crate::warm_start::{ScfWarmStart, Snapshot};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::path::{Path, PathBuf};

const FORMAT: &str = "ferric-optimize-resume";
/// 2: the SCF warm start's carried orbitals are stored (`Body::warm`).
/// A version-1 file (no orbitals) is refused, not resumed cold: with the
/// warm start on it would silently give a different path than the
/// uninterrupted run, and version 1 was never in a release.
const VERSION: u64 = 2;

/// Which coordinates the stored inverse Hessian lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum SearchSpace {
    /// Cartesian BFGS; the Hessian is `3N x 3N`.
    Cartesian,
    /// Redundant internals; the Hessian is over the primitives, which are
    /// regenerated from the (identical) starting geometry on resume.
    Internal,
}

/// The whole state of a BFGS loop at the top of an iteration: what the loop
/// variables hold after `step_idx += 1`. Restoring it and entering the loop
/// gives the same remaining steps as the run that wrote it, given the same
/// energies and gradients at the same geometries.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OptState {
    pub space: SearchSpace,
    /// Cartesian coordinates of the current (accepted) point, Bohr.
    pub x: Vec<f64>,
    pub energy: f64,
    /// Cartesian gradient at `x`.
    pub grad: Vec<f64>,
    /// Inverse Hessian estimate in `space`.
    pub h_inv: Array2<f64>,
    pub prev_energy: f64,
    pub step_idx: usize,
    pub rejected: usize,
    pub fresh_point: bool,
    /// Trust radius (Cartesian, Bohr) or trust scale (internal).
    pub trust: f64,
    /// Every evaluated energy so far, in order.
    pub energy_trace: Vec<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StateBits {
    space: SearchSpace,
    x: Vec<String>,
    energy: String,
    grad: Vec<String>,
    h_dim: usize,
    /// Row-major.
    h_inv: Vec<String>,
    prev_energy: String,
    step_idx: usize,
    rejected: usize,
    fresh_point: bool,
    trust: String,
    energy_trace: Vec<String>,
}

/// [`Snapshot`] as bit patterns. Matrices are row-major.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WarmBits {
    spin: Spin,
    z: Vec<i32>,
    charge: i32,
    multiplicity: usize,
    nbasis: usize,
    /// Columns of the MO matrices (rows are `nbasis`).
    ncol: usize,
    mos_alpha: Vec<String>,
    mos_beta: Option<Vec<String>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Body {
    format: String,
    version: u64,
    build: BuildStamp,
    identity: Vec<IdentityField>,
    state: StateBits,
    /// The SCF warm start's carried solution after this step; `None` with
    /// the warm start off, before any SCF converged, or for a driver whose
    /// carrier is not attached ([`OptPersist::with_warm_start`]).
    warm: Option<WarmBits>,
}

fn encode_warm(w: &Snapshot) -> WarmBits {
    let mat = |m: &Array2<f64>| m.iter().copied().map(bits).collect::<Vec<_>>();
    WarmBits {
        spin: w.spin,
        z: w.z.clone(),
        charge: w.charge,
        multiplicity: w.multiplicity,
        nbasis: w.nbasis,
        ncol: w.mos_alpha.ncols(),
        mos_alpha: mat(&w.mos_alpha),
        mos_beta: w.mos_beta.as_ref().map(mat),
    }
}

fn decode_warm(w: &WarmBits) -> Result<Snapshot, CheckpointError> {
    let mat = |v: &[String], what: &str| -> Result<Array2<f64>, CheckpointError> {
        Array2::from_shape_vec((w.nbasis, w.ncol), unbits_vec(v, what)?).map_err(|_| {
            CheckpointError::Shape {
                array: what.to_string(),
                expected: format!("{} x {}", w.nbasis, w.ncol),
                found: format!("{} values", v.len()),
            }
        })
    };
    Ok(Snapshot {
        spin: w.spin,
        z: w.z.clone(),
        charge: w.charge,
        multiplicity: w.multiplicity,
        nbasis: w.nbasis,
        mos_alpha: mat(w.mos_alpha.as_slice(), "warm.mos_alpha")?,
        mos_beta: w
            .mos_beta
            .as_ref()
            .map(|b| mat(b.as_slice(), "warm.mos_beta"))
            .transpose()?,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileJson {
    /// FNV-1a of the compact JSON of `body`, hex.
    checksum: String,
    body: Body,
}

fn encode(state: &OptState) -> StateBits {
    StateBits {
        space: state.space,
        x: bits_vec(&state.x),
        energy: bits(state.energy),
        grad: bits_vec(&state.grad),
        h_dim: state.h_inv.nrows(),
        h_inv: state.h_inv.iter().copied().map(bits).collect(),
        prev_energy: bits(state.prev_energy),
        step_idx: state.step_idx,
        rejected: state.rejected,
        fresh_point: state.fresh_point,
        trust: bits(state.trust),
        energy_trace: bits_vec(&state.energy_trace),
    }
}

fn decode(s: &StateBits) -> Result<OptState, CheckpointError> {
    let h = unbits_vec(&s.h_inv, "h_inv")?;
    let h_inv =
        Array2::from_shape_vec((s.h_dim, s.h_dim), h).map_err(|_| CheckpointError::Shape {
            array: "h_inv".to_string(),
            expected: format!("{0} x {0}", s.h_dim),
            found: format!("{} values", s.h_inv.len()),
        })?;
    Ok(OptState {
        space: s.space,
        x: unbits_vec(&s.x, "x")?,
        energy: unbits(&s.energy, "energy")?,
        grad: unbits_vec(&s.grad, "grad")?,
        h_inv,
        prev_energy: unbits(&s.prev_energy, "prev_energy")?,
        step_idx: s.step_idx,
        rejected: s.rejected,
        fresh_point: s.fresh_point,
        trust: unbits(&s.trust, "trust")?,
        energy_trace: unbits_vec(&s.energy_trace, "energy_trace")?,
    })
}

fn checksum(body: &Body) -> Result<String, CheckpointError> {
    let bytes = serde_json::to_vec(body)
        .map_err(|e| CheckpointError::Format(format!("cannot encode the state: {e}")))?;
    Ok(format!("{:016x}", fnv1a(&bytes)))
}

/// Encode a resume file.
fn to_bytes(
    identity: &[IdentityField],
    build: &BuildStamp,
    state: &OptState,
    warm: Option<&Snapshot>,
) -> Result<Vec<u8>, CheckpointError> {
    let body = Body {
        format: FORMAT.to_string(),
        version: VERSION,
        build: build.clone(),
        identity: identity.to_vec(),
        state: encode(state),
        warm: warm.map(encode_warm),
    };
    let file = FileJson {
        checksum: checksum(&body)?,
        body,
    };
    serde_json::to_vec(&file)
        .map_err(|e| CheckpointError::Format(format!("cannot encode the state: {e}")))
}

/// Decode and verify a resume file's bytes: format, version, checksum,
/// identity, build. Shapes are checked by [`OptPersist::take_restored`].
fn from_bytes(
    bytes: &[u8],
    identity: &[IdentityField],
    build: &BuildStamp,
) -> Result<(OptState, Option<Snapshot>), CheckpointError> {
    // The version first, from the bare header: a version-1 body also fails
    // the strict body schema (no `warm` member), and that is not the reason
    // to report.
    #[derive(Deserialize)]
    struct Header {
        body: HeaderBody,
    }
    #[derive(Deserialize)]
    struct HeaderBody {
        format: String,
        version: u64,
    }
    let head: Header = serde_json::from_slice(bytes)
        .map_err(|e| CheckpointError::Format(format!("not an optimizer resume file: {e}")))?;
    if head.body.format != FORMAT {
        return Err(CheckpointError::Format(format!(
            "format {:?}, expected {FORMAT:?}",
            head.body.format
        )));
    }
    if head.body.version != VERSION {
        return Err(CheckpointError::Format(format!(
            "optimizer resume file version {} (this build reads version {VERSION}; \
             version 1 did not store the SCF warm-start orbitals, so continuing it \
             would not repeat the uninterrupted run)",
            head.body.version
        )));
    }
    let file: FileJson = serde_json::from_slice(bytes)
        .map_err(|e| CheckpointError::Format(format!("not an optimizer resume file: {e}")))?;
    let body = &file.body;
    let computed = checksum(body)?;
    if computed != file.checksum {
        return Err(CheckpointError::Checksum {
            stored: u64::from_str_radix(&file.checksum, 16).unwrap_or(0),
            computed: u64::from_str_radix(&computed, 16).unwrap_or(0),
        });
    }
    check_identity(&body.identity, &body.build, identity, build)?;
    let warm = body.warm.as_ref().map(decode_warm).transpose()?;
    Ok((decode(&body.state)?, warm))
}

/// The fields the optimizer adds to the caller's identity: the atoms, the
/// starting coordinates and the settings that decide the step sequence.
fn optimizer_fields(mol: &Molecule, opt: &OptimizeConfig) -> Vec<IdentityField> {
    let search = opt.requested_search();
    let mut out = vec![field(
        "geometry_driver",
        FieldClass::Method,
        "minimize".into(),
    )];
    out.extend(molecule_fields(mol, "start_coordinates"));
    for (name, value) in [
        ("optimize.trust_radius", bits(opt.trust_radius)),
        ("optimize.coordinates", format!("{:?}", search.coord_system)),
        (
            "optimize.initial_hessian",
            format!("{:?}", search.initial_hessian),
        ),
        (
            "optimize.trust_update",
            format!("{:?}", search.trust_update),
        ),
        ("optimize.scf_warm_start", opt.scf_warm_start.to_string()),
    ] {
        out.push(field(name, FieldClass::Method, value));
    }
    out
}

/// What a BFGS loop does with its state: the per-step record, the last
/// geometry, the resume file, and the state it starts from.
pub(crate) struct OptPersist<'w> {
    /// For the XYZ file and the record's coordinates; `None` for a loop over
    /// a coordinate vector that is not a molecule (periodic cells).
    template: Option<Molecule>,
    last_geometry: Option<PathBuf>,
    resume: Option<(PathBuf, Vec<IdentityField>, BuildStamp)>,
    restored: Option<OptState>,
    /// The driver's SCF warm start: its carried orbitals are saved with each
    /// state and handed back on resume.
    warm: Option<&'w RefCell<ScfWarmStart>>,
    restored_warm: Option<Snapshot>,
}

impl<'w> OptPersist<'w> {
    /// The record only: no files, nothing restored.
    pub(crate) fn records_only() -> Self {
        Self {
            template: None,
            last_geometry: None,
            resume: None,
            restored: None,
            warm: None,
            restored_warm: None,
        }
    }

    /// Save `warm`'s carried orbitals with every state, and hand a restored
    /// file's orbitals to it (at [`OptPersist::take_restored`]), so a resumed
    /// run with the warm start on starts its next SCF from the same orbitals
    /// as the uninterrupted run.
    pub(crate) fn with_warm_start(mut self, warm: &'w RefCell<ScfWarmStart>) -> Self {
        self.warm = Some(warm);
        self
    }

    /// The bookkeeping `opt.restart` asks for an optimization starting at
    /// `mol`. With a resume file that exists, it is read and verified here,
    /// before any energy is evaluated.
    pub(crate) fn for_molecule(mol: &Molecule, opt: &OptimizeConfig) -> Result<Self, FerricError> {
        let mut out = Self {
            template: Some(mol.clone()),
            last_geometry: opt.restart.last_geometry.clone(),
            resume: None,
            restored: None,
            warm: None,
            restored_warm: None,
        };
        let Some(ResumeSpec {
            path,
            identity,
            build,
        }) = opt.restart.resume.as_ref()
        else {
            return Ok(out);
        };
        let mut identity = identity.clone();
        identity.extend(optimizer_fields(mol, opt));
        match std::fs::read(path) {
            Ok(bytes) => {
                let (state, warm) = from_bytes(&bytes, &identity, build)
                    .map_err(|e| resume_error(path, "optimizer resume file", &e))?;
                out.restored_warm = warm;
                println!(
                    "Resuming the optimization from {} at step {} (E = {:.10} Ha, {} \
                     evaluations so far)",
                    path.display(),
                    state.step_idx,
                    state.energy,
                    state.energy_trace.len()
                );
                out.restored = Some(state);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                println!(
                    "Optimizer resume file {} does not exist yet; starting from the \
                     input geometry and writing it after every step",
                    path.display()
                );
            }
            Err(e) => {
                let err = CheckpointError::Io {
                    path: path.display().to_string(),
                    detail: e.to_string(),
                };
                return Err(resume_error(path, "optimizer resume file", &err));
            }
        }
        out.resume = Some((path.clone(), identity, build.clone()));
        Ok(out)
    }

    /// The restored state, checked against this loop's shape. Taken once.
    pub(crate) fn take_restored(
        &mut self,
        space: SearchSpace,
        n_coord: usize,
        n_hess: usize,
    ) -> Result<Option<OptState>, FerricError> {
        let Some(state) = self.restored.take() else {
            return Ok(None);
        };
        if let (Some(cell), Some(snap)) = (self.warm, self.restored_warm.take()) {
            cell.borrow_mut().restore(snap);
        }
        let path = self
            .resume
            .as_ref()
            .map_or_else(|| Path::new("?").to_path_buf(), |r| r.0.clone());
        let bad = |what: String| {
            resume_error(
                &path,
                "optimizer resume file",
                &CheckpointError::Format(what),
            )
        };
        if state.space != space {
            return Err(bad(format!(
                "it holds a {:?} search, this run is {:?} (internal coordinates that \
                 could not be built fall back to Cartesian)",
                state.space, space
            )));
        }
        if state.x.len() != n_coord
            || state.grad.len() != n_coord
            || state.h_inv.nrows() != n_hess
            || state.energy_trace.is_empty()
        {
            return Err(bad(format!(
                "its state has {} coordinates, {} gradient components and a {}x{} \
                 Hessian; this run needs {n_coord}, {n_coord} and {n_hess}x{n_hess}",
                state.x.len(),
                state.grad.len(),
                state.h_inv.nrows(),
                state.h_inv.ncols()
            )));
        }
        Ok(Some(state))
    }

    /// Record an evaluated point (and write it as the last geometry when it
    /// was accepted).
    pub(crate) fn evaluated(
        &self,
        step: usize,
        x: &[f64],
        energy: f64,
        grad: &[f64],
        step_norm: f64,
        accepted: bool,
    ) {
        let point = GeomPoint {
            step,
            energy,
            gradient: grad,
            step_norm,
            accepted,
        };
        match &self.template {
            Some(t) => record_point(
                "optimize",
                self.last_geometry.as_deref(),
                &molecule_at(t, x),
                point,
            ),
            None => step_record("optimize", point, x),
        }
    }

    /// Whether [`OptPersist::save`] writes anything (so the caller can skip
    /// building the state).
    pub(crate) fn saving(&self) -> bool {
        self.resume.is_some()
    }

    /// Replace the resume file with `state`. A failure is an error: the run
    /// was asked to be resumable.
    pub(crate) fn save(&self, state: &OptState) -> Result<(), FerricError> {
        let Some((path, identity, build)) = &self.resume else {
            return Ok(());
        };
        let warm = self.warm.map(|w| w.borrow());
        let snap = warm.as_ref().and_then(|w| w.carried());
        let bytes = to_bytes(identity, build, state, snap)
            .map_err(|e| resume_error(path, "optimizer resume file", &e))?;
        write_atomic(path, &bytes).map_err(|e| {
            FerricError::General(format!(
                "could not write the optimizer resume file {}: {e}",
                path.display()
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build() -> BuildStamp {
        BuildStamp {
            version: "0.0.0".into(),
            commit: Some("abc".into()),
            dirty: Some(false),
        }
    }

    fn state() -> OptState {
        OptState {
            space: SearchSpace::Cartesian,
            x: vec![0.1, -0.0, f64::MIN_POSITIVE],
            energy: -1.5,
            grad: vec![1e-300, 2.0, -3.0],
            h_inv: Array2::from_shape_fn((3, 3), |(i, j)| (i * 3 + j) as f64 / 7.0),
            prev_energy: -1.25,
            step_idx: 4,
            rejected: 1,
            fresh_point: false,
            trust: 0.05,
            energy_trace: vec![-1.0, -1.25, -1.5, -1.4],
        }
    }

    fn id() -> Vec<IdentityField> {
        vec![field("method", FieldClass::Method, "rhf".into())]
    }

    #[test]
    fn a_state_round_trips_bit_for_bit() {
        let bytes = to_bytes(&id(), &build(), &state(), None).unwrap();
        let (back, warm) = from_bytes(&bytes, &id(), &build()).unwrap();
        assert!(warm.is_none());
        let s = state();
        assert_eq!(back.x.len(), 3);
        for (a, b) in back.x.iter().zip(&s.x) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(back, s);
    }

    #[test]
    fn a_flipped_digit_fails_the_checksum() {
        let mut text =
            String::from_utf8(to_bytes(&id(), &build(), &state(), None).unwrap()).unwrap();
        let at = text.find("\"energy\":\"").unwrap() + 12;
        let c = text.as_bytes()[at];
        let swapped = if c == b'0' { "1" } else { "0" };
        text.replace_range(at..=at, swapped);
        let err = from_bytes(text.as_bytes(), &id(), &build()).unwrap_err();
        assert!(matches!(err, CheckpointError::Checksum { .. }), "{err}");
    }

    #[test]
    fn another_identity_or_build_is_refused() {
        let bytes = to_bytes(&id(), &build(), &state(), None).unwrap();
        let other = vec![field("method", FieldClass::Method, "uhf".into())];
        let err = from_bytes(&bytes, &other, &build()).unwrap_err();
        assert!(matches!(err, CheckpointError::Identity(_)), "{err}");
        assert!(err.to_string().contains("method"), "{err}");
        let b2 = BuildStamp {
            commit: Some("def".into()),
            ..build()
        };
        let err = from_bytes(&bytes, &id(), &b2).unwrap_err();
        assert!(matches!(err, CheckpointError::OtherBuild { .. }), "{err}");
    }

    fn snapshot() -> Snapshot {
        Snapshot {
            spin: Spin::Unrestricted,
            z: vec![8, 1],
            charge: 0,
            multiplicity: 2,
            nbasis: 3,
            mos_alpha: Array2::from_shape_fn((3, 2), |(i, j)| (i as f64 - 1.3) * (j as f64 + 0.7)),
            mos_beta: Some(Array2::from_shape_fn((3, 2), |(i, j)| {
                if i == j {
                    -0.0
                } else {
                    1e-310
                }
            })),
        }
    }

    #[test]
    fn warm_orbitals_round_trip_bit_for_bit() {
        let bytes = to_bytes(&id(), &build(), &state(), Some(&snapshot())).unwrap();
        let (back, warm) = from_bytes(&bytes, &id(), &build()).unwrap();
        assert_eq!(back, state());
        let w = warm.expect("the warm orbitals were stored");
        let bits = |m: &Array2<f64>| m.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let s = snapshot();
        assert_eq!(bits(&w.mos_alpha), bits(&s.mos_alpha));
        assert_eq!(
            bits(w.mos_beta.as_ref().unwrap()),
            bits(s.mos_beta.as_ref().unwrap())
        );
        assert_eq!(w, s);
    }

    /// A version-1 file (written before the warm-start orbitals were stored)
    /// is refused with a message naming the version, never resumed.
    #[test]
    fn a_version_one_file_is_refused() {
        let text = String::from_utf8(to_bytes(&id(), &build(), &state(), None).unwrap()).unwrap();
        // The version-1 layout: no `warm` member, version 1.
        let v1 = text
            .replace(",\"warm\":null", "")
            .replace("\"version\":2", "\"version\":1");
        assert_ne!(v1, text);
        let err = from_bytes(v1.as_bytes(), &id(), &build()).unwrap_err();
        assert!(matches!(err, CheckpointError::Format(_)), "{err}");
        assert!(err.to_string().contains("version 1"), "{err}");
    }
}
